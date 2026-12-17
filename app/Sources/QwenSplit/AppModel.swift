import AppKit
import Foundation
import Observation

enum Role: String, CaseIterable, Identifiable {
    case controller, helper, off
    var id: String { rawValue }
    var title: String {
        switch self {
        case .controller: "Controller"
        case .helper: "Helper"
        case .off: "Off"
        }
    }
}

/// The app starts and stops one qwensplit process, and asks `qwensplit status` what it does.
/// qwensplit keeps all the logic; this class only runs it.
@MainActor @Observable
final class AppModel {
    let home = FileManager.default.homeDirectoryForCurrentUser
    var data: URL { home.appending(path: "QwenSplit") } // the controller's folder
    var share: URL { home.appending(path: "QwenShare") } // the helper's folder; the launcher uses this name
    let resources = Bundle.main.resourceURL ?? URL(filePath: ".")
    var log: URL { home.appending(path: "Library/Logs/QwenSplit.log") }

    var role: Role = Role(rawValue: UserDefaults.standard.string(forKey: "role") ?? "") ?? .off
    /// The owner's memory limit for this Mac in GB. 0 means what qwensplit computes from the free memory.
    var limitGB: Int = UserDefaults.standard.integer(forKey: "limitGB")
    var status: MacStatus?
    var problem: String? // the last error, for the owner
    var ended: String? // why the process ended by itself

    private var process: Process?
    private var timer: Timer?
    private var fixture = false // a picture for --snapshot: runs nothing

    init() {
        timer = Timer.scheduledTimer(withTimeInterval: 3, repeats: true) { [weak self] _ in
            Task { @MainActor in await self?.refresh() }
        }
        start()
        Task { await refresh() }
    }

    init(fixture s: MacStatus, role r: Role) {
        fixture = true
        status = s
        role = r
        limitGB = 0
    }

    var running: Bool { process?.isRunning ?? (fixture && role != .off) }

    var live: Live? {
        switch role {
        case .controller: status?.Controller
        case .helper: status?.Helper
        case .off: nil
        }
    }

    func setRole(_ r: Role) {
        guard r != role else { return }
        stop()
        role = r
        UserDefaults.standard.set(r.rawValue, forKey: "role")
        start()
    }

    func setLimit(_ gb: Int) {
        guard gb != limitGB else { return }
        limitGB = gb
        UserDefaults.standard.set(gb, forKey: "limitGB")
        if running { // qwensplit reads the limit when it starts
            stop()
            start()
        }
    }

    func start() {
        ended = nil
        if fixture { return }
        let p = Process()
        var env = ProcessInfo.processInfo.environment
        switch role {
        case .off:
            return
        case .controller:
            p.executableURL = resources.appending(path: "qwensplit")
            p.arguments = ["-data", data.path, "-engine", resources.appending(path: "mlx-asm").path,
                           "-dist", resources.appending(path: "dist").path]
            if limitGB > 0 { p.arguments! += ["-max-mib", String(limitGB * 1024)] }
        case .helper:
            guard FileManager.default.fileExists(atPath: share.appending(path: "qwen-share.sh").path) else {
                return // the menu asks for the command from the controller first
            }
            p.executableURL = URL(filePath: "/bin/sh")
            p.arguments = [share.appending(path: "qwen-share.sh").path]
            p.currentDirectoryURL = share
            env["QWEN_MAX_MIB"] = limitGB > 0 ? String(limitGB * 1024) : ""
        }
        p.environment = env
        try? FileManager.default.createDirectory(at: log.deletingLastPathComponent(), withIntermediateDirectories: true)
        if !FileManager.default.fileExists(atPath: log.path) {
            FileManager.default.createFile(atPath: log.path, contents: nil)
        }
        if let out = try? FileHandle(forWritingTo: log) {
            out.seekToEndOfFile()
            p.standardOutput = out
            p.standardError = out
        }
        p.terminationHandler = { [weak self] done in
            let code = done.terminationStatus
            Task { @MainActor [weak self] in
                guard let self, self.process === done else { return } // stop() forgets the process first
                self.process = nil
                self.ended = "qwensplit ended by itself (code \(code)). The log says why."
            }
        }
        do {
            try p.run()
            process = p
        } catch {
            problem = "qwensplit does not start: \(error.localizedDescription)"
        }
    }

    /// stop sends SIGTERM: qwensplit ends its engine first.
    func stop() {
        guard let p = process else { return }
        process = nil
        p.terminate()
        let deadline = Date().addingTimeInterval(8)
        while p.isRunning && Date() < deadline { usleep(100_000) }
        if p.isRunning { kill(p.processIdentifier, SIGKILL) }
    }

    func refresh() async {
        let r = await qwensplit(["status"])
        guard r.code == 0, let s = try? JSONDecoder().decode(MacStatus.self, from: Data(r.out.utf8)) else {
            problem = "qwensplit status: " + (r.err.isEmpty ? "no answer" : r.err)
            return
        }
        status = s
        if problem?.hasPrefix("qwensplit status") == true { problem = nil }
    }

    /// act runs a command that changes something, then reads the status again.
    /// confirmRemove asks before a model goes. NSAlert, because a SwiftUI alert closes the menu bar window.
    func confirmRemove(_ m: ModelOnDisk) {
        NSApp.activate(ignoringOtherApps: true)
        if Self.removeAlert(m).runModal() == .alertFirstButtonReturn {
            Task { await act(["remove", m.id]) }
        }
    }

    static func removeAlert(_ m: ModelOnDisk) -> NSAlert {
        let a = NSAlert()
        a.alertStyle = .warning
        a.icon = NSImage(systemSymbolName: "externaldrive.badge.minus", accessibilityDescription: nil)
        a.messageText = "Remove \(m.Name)?"
        a.informativeText = "This deletes \(gigabytes(m.Bytes)) from this Mac. To use the model again, copy or download it again."
        let remove = a.addButton(withTitle: "Remove")
        remove.hasDestructiveAction = true
        a.addButton(withTitle: "Cancel")
        return a
    }

    func act(_ args: [String]) async {
        let r = await qwensplit(args)
        problem = r.code == 0 ? nil : r.err.trimmingCharacters(in: .whitespacesAndNewlines)
        await refresh()
    }

    func connect(_ pasted: String) async {
        await act(["connect", pasted])
        if problem == nil && role == .helper && !running { start() }
    }

    func qwensplit(_ args: [String]) async -> (code: Int32, out: String, err: String) {
        let bin = resources.appending(path: "qwensplit")
        let base = ["-data", data.path, "-share", share.path]
        return await Task.detached {
            let p = Process()
            p.executableURL = bin
            p.arguments = base + args
            let out = Pipe(), err = Pipe()
            p.standardOutput = out
            p.standardError = err
            do { try p.run() } catch { return (-1, "", error.localizedDescription) }
            let o = out.fileHandleForReading.readDataToEndOfFile()
            let e = err.fileHandleForReading.readDataToEndOfFile()
            p.waitUntilExit()
            return (p.terminationStatus, String(decoding: o, as: UTF8.self), String(decoding: e, as: UTF8.self))
        }.value
    }

    func openChat() {
        if let u = URL(string: status?.Controller?.Chat ?? "http://127.0.0.1:18113") { NSWorkspace.shared.open(u) }
    }

    func openLog() { NSWorkspace.shared.open(log) }

    func copyCommand() {
        guard let c = status?.Controller?.Command else { return }
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(c, forType: .string)
    }

    func quit() {
        stop()
        NSApp.terminate(nil)
    }
}
