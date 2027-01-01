#!/bin/zsh
# make mac-signed: what macOS says about a zip of app/sign.sh, and whether its engine still works.
# usage: app/check-signed.sh <signed zip> <work folder>. It loads no model and opens no port.
# The engine gets a model file with no tensors: it compiles its shaders, builds the GPU pipelines, and
# then misses the first tensor. It does that as the controller runs it, and in the sandbox of a helper.
set -eu
ROOT=${0:A:h:h} ZIP=${1:A} W=${2:A}
rm -rf $W; mkdir -p $W/helper/src/metal
ditto -x -k $ZIP $W
APP=$W/QwenSplit.app R=$W/QwenSplit.app/Contents/Resources
xattr -w com.apple.quarantine "0081;00000000;Safari;" $APP # a download, as on another Mac

codesign --verify --deep --strict --verbose=2 $APP
xcrun stapler validate $APP
spctl -a -vv $APP 2>&1 | tee $W/spctl.txt
grep -q "source=Notarized Developer ID" $W/spctl.txt
for p in $APP/Contents/MacOS/QwenSplit $R/qwensplit $R/mlx-asm/build/mlx-asm $R/dist/qwensplit $R/dist/mlx-asm; do
  codesign --verify --strict $p
  codesign -dv $p 2>&1 | grep -q 'flags=.*runtime' || { echo "no hardened runtime: $p"; exit 1; }
done

/usr/bin/python3 -I - $W/empty.gguf <<'P'
import struct, sys
s = lambda b: struct.pack("<Q", len(b)) + b
open(sys.argv[1], "wb").write(
    (b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + s(b"general.architecture") + struct.pack("<I", 8) + s(b"qwen4exp")).ljust(4096, b"\0"))
P
pipelines() { # name, log
  cat $2
  if grep -qE 'compile error|missing kernel|pso .* failed' $2 || ! grep -q 'missing tensor token_embd.weight' $2; then
    echo "FAIL: $1"; exit 1
  fi
  echo "ok: $1"
}
(cd $R/mlx-asm && ./build/mlx-asm $W/empty.gguf --backend metal -p x) > $W/engine.txt 2>&1 || true
pipelines "the signed engine builds its GPU pipelines" $W/engine.txt

H=$W/helper
cp $R/dist/qwensplit $R/dist/mlx-asm $W/empty.gguf $H/
cp $R/mlx-asm/src/metal/*.metal $H/src/metal/
PROFILE=$(sed -n "/ -p '\$/,/^' \/bin\/sh/p" $ROOT/qwensplit/launcher.sh | sed '1d;$d')
[[ $PROFILE == *"(deny default)"* ]] || { echo "no sandbox profile in launcher.sh"; exit 1; }
box() { (cd $H && env -i HOME=$H TMPDIR=$H PATH=/usr/bin:/bin /usr/bin/sandbox-exec -D DIR=$H -p "$PROFILE" "$@") }
box ./mlx-asm empty.gguf --backend metal -p x > $W/helper.txt 2>&1 || true
pipelines "the signed engine builds them in the helper's sandbox" $W/helper.txt
box ./qwensplit -data $H/data -share $H/share status > /dev/null
echo "ok: the signed qwensplit runs in the helper's sandbox"
