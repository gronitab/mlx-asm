import AppKit
import SwiftUI

/// `QwenSplit --snapshot <dir>` draws the menu from fixed states into PNG files, light and dark,
/// without a menu bar and without qwensplit. It is how the screens are checked on a Mac in CI.
/// The JSON has the shape of `qwensplit status`; the decoder is the app's own.
@MainActor
enum Snapshot {
    static let models = """
      "Models": [
        {"ID": "base", "Name": "Qwen4 35B, 8-bit, and the draft model", "Bytes": 37912345600, "InUse": true},
        {"ID": "q4", "Name": "4-bit experts", "Bytes": 17448304640, "InUse": false}
      ]
    """
    static let mac = #""Mac": {"Chip": "Apple M4 Pro", "MacOS": "15.6", "TotalMiB": 24576, "FreePct": 62}, "BudgetMiB": 7864"#

    static let states: [(String, Role, String)] = [
        ("controller", .controller, """
        {\(mac),
         "Controller": {"Role": "controller", "Doing": "the model runs with layers 22-39 on 2 other Macs",
           "Share": {"Bits": 4, "Layer": 22, "MiniCacheMiB": 4000}, "Bits": 4,
           "Chat": "http://127.0.0.1:18113", "Command": "curl -fsSk --pinnedpubkey 'sha256//x' https://192.168.1.20:18112/launcher -o qwen-share.sh && sh qwen-share.sh",
           "Helpers": [{"Mac": {"Chip": "Apple M1 Pro", "MacOS": "15.5", "TotalMiB": 32768, "FreePct": 70}, "At": "192.168.1.30", "Layer": 22, "End": 34},
                       {"Mac": {"Chip": "Apple M2", "MacOS": "15.5", "TotalMiB": 16384, "FreePct": 66}, "At": "192.168.1.32", "Layer": 34, "End": 40}]},
         "Pending": [{"Code": "482913", "From": "192.168.1.31", "MinutesLeft": 9}],
         "Peers": [{"Pin": "cGluIG9mIHRoZSBNYWNCb29r", "From": "192.168.1.30", "Since": "2026-12-17"}],
        \(models), "Launcher": false}
        """),
        ("helper", .helper, """
        {"Mac": {"Chip": "Apple M1 Pro", "MacOS": "15.5", "TotalMiB": 32768, "FreePct": 70}, "BudgetMiB": 13107,
         "Helper": {"Role": "helper", "Doing": "downloading the model: 40% of 9.8 GB",
           "Share": {"Bits": 4, "Layer": 31, "MiniCacheMiB": 4000, "FarCacheMiB": 3000},
           "Controller": "qwensplit-0a1b2c3d4e5f", "PairCode": "482913"},
         "Pending": [], "Peers": [],
         "Models": [{"ID": "helper", "Name": "Model part lent to the controller", "Bytes": 3921000000, "InUse": true}],
         "Launcher": true}
        """),
        ("helper-new", .helper, """
        {"Mac": {"Chip": "Apple M1 Pro", "MacOS": "15.5", "TotalMiB": 32768, "FreePct": 70}, "BudgetMiB": 13107,
         "Pending": [], "Peers": [], "Models": [], "Launcher": false}
        """),
        ("off", .off, """
        {\(mac), "Pending": [], "Peers": [], \(models.replacingOccurrences(of: "true", with: "false")), "Launcher": false}
        """),
    ]

    static func run(into dir: URL) {
        _ = NSApplication.shared
        NSApp.setActivationPolicy(.accessory)
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        for (name, role, json) in states {
            let status: MacStatus
            do {
                status = try JSONDecoder().decode(MacStatus.self, from: Data(json.utf8))
            } catch {
                FileHandle.standardError.write(Data("snapshot \(name): \(error)\n".utf8))
                exit(1)
            }
            for dark in [false, true] {
                let view = MenuView(model: AppModel(fixture: status, role: role))
                    .background(Color(nsColor: .windowBackgroundColor))
                write(NSHostingView(rootView: view), dark: dark, to: dir.appending(path: "screen-\(name)-\(dark ? "dark" : "light").png"))
            }
        }
        let remove = ModelOnDisk(id: "q4", Name: "4-bit experts", Bytes: 17448304640, InUse: false)
        for dark in [false, true] {
            let a = AppModel.removeAlert(remove)
            a.window.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
            a.layout()
            if let v = a.window.contentView {
                write(v, dark: dark, to: dir.appending(path: "screen-remove-\(dark ? "dark" : "light").png"), sized: false)
            }
        }
    }

    static func write(_ v: NSView, dark: Bool, to url: URL, sized: Bool = true) {
        let appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
        v.appearance = appearance
        if sized {
            v.frame = NSRect(origin: .zero, size: v.fittingSize)
        }
        let w = NSWindow(contentRect: v.frame, styleMask: [.borderless], backing: .buffered, defer: false)
        w.appearance = appearance
        if sized { w.contentView = v }
        v.layoutSubtreeIfNeeded()
        RunLoop.main.run(until: Date().addingTimeInterval(0.5)) // let SwiftUI lay out and draw
        guard let rep = v.bitmapImageRepForCachingDisplay(in: v.bounds),
              let out = v.bitmapImageRepForCachingDisplay(in: v.bounds) else { return }
        v.cacheDisplay(in: v.bounds, to: rep)
        // A window's own background (a visual effect view) is not in the cache: paint it first,
        // or light text in dark mode lands on nothing.
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: out)
        (appearance ?? NSAppearance.currentDrawing()).performAsCurrentDrawingAppearance {
            NSColor.windowBackgroundColor.setFill()
            NSRect(origin: .zero, size: v.bounds.size).fill()
        }
        rep.draw(in: NSRect(origin: .zero, size: v.bounds.size), from: .zero, operation: .sourceOver, fraction: 1,
                 respectFlipped: true, hints: nil)
        NSGraphicsContext.restoreGraphicsState()
        try? out.representation(using: .png, properties: [:])?.write(to: url)
        print("wrote \(url.path) \(Int(v.bounds.width))x\(Int(v.bounds.height))")
    }
}
