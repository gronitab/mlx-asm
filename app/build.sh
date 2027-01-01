#!/bin/sh
# Builds QwenSplit.app: the menu bar app, with qwensplit and the engine inside. See docs/app.md.
# On a Mac it builds everything. In a Linux pod with the Darwin SDK (. /opt/ios-linux/env.sh) it builds
# the app and qwensplit, and takes the engine from ENGINE=<an mlx-asm built for apple-m1 on a Mac>.
# NO_ENGINE=1 builds an app without an engine, to check that the rest compiles.
# OUT receives the app (default: build/app in the repository). The app is for the owner's Macs only.
set -eu
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=${OUT:-$ROOT/build/app}
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd) # the steps below run in other folders
APP="$OUT/QwenSplit.app"
RES="$APP/Contents/Resources"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$RES/mlx-asm/build" "$RES/mlx-asm/src/metal" "$RES/dist"

# The menu bar program.
if [ "$(uname -s)" = Darwin ]; then
  swift build -c release --arch arm64 --package-path "$ROOT/app" --scratch-path "$OUT/swift"
  cp "$(swift build -c release --arch arm64 --package-path "$ROOT/app" --scratch-path "$OUT/swift" --show-bin-path)/QwenSplit" "$APP/Contents/MacOS/"
else
  X=${DARWIN_SDK:-$HOME/.config/xtool/darwin.xtoolsdk}
  DEV="$X/Xcode.app/Contents/Developer"
  [ -d "$DEV" ] || { echo "build.sh: no Darwin SDK at $X; run . /opt/ios-linux/env.sh first" >&2; exit 1; }
  TC="$DEV/Toolchains/XcodeDefault.xctoolchain/usr/lib"
  # The SDK's SwiftUI macros (@State) need xtool's macro server, and `if #available` needs clang's runtime.
  swiftc -O -target arm64-apple-macos15 -sdk "$DEV/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk" \
    -resource-dir "$TC/swift" -parse-as-library $TC/clang/*/lib/darwin/libclang_rt.osx.a \
    -external-plugin-path "$X/toolset/plugins#$X/toolset/bin/OpenAppleMacrosServer" \
    -use-ld=lld -ld-path="$X/toolset/bin/ld64.lld" -module-name QwenSplit \
    -o "$APP/Contents/MacOS/QwenSplit" "$ROOT"/app/Sources/QwenSplit/*.swift
fi

# qwensplit runs here as the controller, and the controller hands dist/ to a helping Mac.
(cd "$ROOT/qwensplit" && GOOS=darwin GOARCH=arm64 CGO_ENABLED=0 go build -trimpath -o "$RES/qwensplit" .)
cp "$RES/qwensplit" "$RES/dist/qwensplit"

# The engine, built for every Apple chip, so that one copy serves both Macs.
if [ "$(uname -s)" = Darwin ] && [ -z "${ENGINE:-}" ] && [ "${NO_ENGINE:-}" != 1 ]; then
  MACOSX_DEPLOYMENT_TARGET=15.0 make -C "$ROOT" BUILD=build-m1 CPU=apple-m1 build-m1/mlx-asm
  ENGINE="$ROOT/build-m1/mlx-asm"
fi
if [ -n "${ENGINE:-}" ]; then
  cp "$ENGINE" "$RES/mlx-asm/build/mlx-asm"
  cp "$ENGINE" "$RES/dist/mlx-asm"
elif [ "${NO_ENGINE:-}" != 1 ]; then
  echo "build.sh: no engine. Set ENGINE=<mlx-asm built on a Mac>, or NO_ENGINE=1 for an app that cannot serve" >&2
  exit 1
fi
cp "$ROOT"/src/metal/*.metal "$RES/mlx-asm/src/metal/"

# The commit goes into the app, so that app/sign.sh can refuse an app of another commit.
COMMIT=$(git -C "$ROOT" describe --always --dirty --abbrev=40 --exclude='*')
BUILD=$(git -C "$ROOT" rev-list --count HEAD)
cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleExecutable</key><string>QwenSplit</string>
  <key>CFBundleIdentifier</key><string>io.github.gronitab.qwensplit</string>
  <key>CFBundleName</key><string>Qwen Split</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>0.1</string>
  <key>CFBundleVersion</key><string>$BUILD</string>
  <key>QwenSplitCommit</key><string>$COMMIT</string>
  <key>LSMinimumSystemVersion</key><string>15.0</string>
  <key>LSUIElement</key><true/>
  <key>NSLocalNetworkUsageDescription</key><string>Qwen Split finds your other Macs and runs the model together with them.</string>
</dict></plist>
PLIST

# An ad-hoc signature: enough to run on the Mac that built it. app/sign.sh signs for other Macs.
if command -v codesign >/dev/null && [ "$(uname -s)" = Darwin ]; then
  codesign --force --deep -s - "$APP"
fi
echo "built $APP"
