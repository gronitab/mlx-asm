// swift-tools-version:5.9
// The menu bar app for qwensplit. It runs the bundled qwensplit and reads `qwensplit status`.
// See docs/app.md. Build the app with ./build.sh; `swift build` checks the code only.
import PackageDescription

let package = Package(
    name: "QwenSplit",
    platforms: [.macOS(.v14)],
    targets: [.executableTarget(name: "QwenSplit", path: "Sources/QwenSplit")]
)
