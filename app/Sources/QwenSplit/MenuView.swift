import SwiftUI

@main
struct QwenSplitApp: App {
    @State private var model = AppModel()

    var body: some Scene {
        MenuBarExtra {
            MenuView(model: model)
        } label: {
            Image(systemName: model.running ? "cpu.fill" : "cpu")
        }
        .menuBarExtraStyle(.window)
    }
}

struct MenuView: View {
    @Bindable var model: AppModel
    @State private var pasted = ""
    @State private var removing: ModelOnDisk?
    @State private var limit: Double = 0

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            header
            Picker("Role", selection: Binding(get: { model.role }, set: { model.setRole($0) })) {
                ForEach(Role.allCases) { Text($0.title).tag($0) }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            memory
            switch model.role {
            case .controller: controller
            case .helper: helper
            case .off: EmptyView()
            }
            Divider()
            models
            if let p = model.problem ?? model.ended {
                Text(p).font(.caption).foregroundStyle(.red).fixedSize(horizontal: false, vertical: true)
            }
            Divider()
            HStack {
                Button("Show log") { model.openLog() }
                Spacer()
                Button("Quit") { model.quit() }
            }
        }
        .padding(14)
        .frame(width: 340)
        .onAppear { limit = Double(model.limitGB) }
        .alert("Remove \(removing?.Name ?? "")?", isPresented: Binding(get: { removing != nil }, set: { if !$0 { removing = nil } }),
               presenting: removing) { m in
            Button("Remove \(gigabytes(m.Bytes))", role: .destructive) { Task { await model.act(["remove", m.id]) } }
            Button("Cancel", role: .cancel) {}
        } message: { _ in
            Text("This deletes the files from this Mac. To use the model again, copy or download it again.")
        }
    }

    private var header: some View {
        VStack(alignment: .leading, spacing: 2) {
            Text("Qwen Split").font(.headline)
            Group {
                if model.role == .off {
                    Text("Off. This Mac does not run the model.")
                } else if let l = model.live {
                    Text(l.Doing.prefix(1).uppercased() + l.Doing.dropFirst())
                } else if model.role == .helper && model.status?.Launcher == false {
                    Text("Paste the command from the controller below.")
                } else {
                    Text(model.running ? "Starting" : "Stopped")
                }
            }
            .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            if model.ended != nil && model.role != .off {
                Button("Start again") { model.start() }.controlSize(.small)
            }
        }
    }

    private var memory: some View {
        let total = max(1, (model.status?.Mac.TotalMiB ?? 16384) / 1024)
        return VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text("Memory limit")
                Spacer()
                Text(limit < 1 ? "Automatic (\(gib(model.status?.BudgetMiB ?? 0)) now)" : "\(Int(limit)) GB of \(total) GB")
                    .foregroundStyle(.secondary)
            }
            .font(.caption)
            Slider(value: $limit, in: 0...Double(total), step: 1) { editing in
                if !editing { model.setLimit(Int(limit)) }
            }
            .controlSize(.small)
        }
    }

    @ViewBuilder private var controller: some View {
        HStack {
            Button("Open chat") { model.openChat() }.disabled(!model.running)
            Button("Copy helper command") { model.copyCommand() }.disabled(model.status?.Controller?.Command == nil)
        }
        if let h = model.status?.Controller?.Helper, let s = model.status?.Controller?.Share {
            Text("Helper \(h.Chip), \(gib(h.TotalMiB)): layers \(s.Layer)-39").font(.caption)
        }
        if let pending = model.status?.Pending, !pending.isEmpty {
            Text("Pairing").font(.subheadline.bold())
            ForEach(pending) { p in
                HStack {
                    VStack(alignment: .leading) {
                        Text(p.Code).font(.system(.title3, design: .monospaced))
                        Text("\(p.From), \(p.MinutesLeft) min left").font(.caption).foregroundStyle(.secondary)
                    }
                    Spacer()
                    Button("Approve") { Task { await model.act(["approve", p.Code]) } }
                }
            }
            Text("Approve only when the other Mac shows the same code.").font(.caption).foregroundStyle(.secondary)
        }
        if let peers = model.status?.Peers, !peers.isEmpty {
            Text("Paired Macs").font(.subheadline.bold())
            ForEach(peers) { p in
                HStack {
                    Text(p.Note.isEmpty ? String(p.Pin.prefix(12)) : p.Note).font(.caption).lineLimit(1)
                    Spacer()
                    Button("Forget") { Task { await model.act(["forget", p.Pin]) } }.controlSize(.small)
                }
            }
        }
    }

    @ViewBuilder private var helper: some View {
        if let code = model.status?.Helper?.PairCode, !code.isEmpty {
            VStack(alignment: .leading) {
                Text("Pairing code").font(.subheadline.bold())
                Text(code).font(.system(.title, design: .monospaced))
                Text("Approve it in the controller's menu if it shows the same code.").font(.caption).foregroundStyle(.secondary)
            }
        }
        if let c = model.status?.Helper?.Controller {
            Text("Controller: \(c)").font(.caption).foregroundStyle(.secondary)
        }
        if model.status?.Launcher == true {
            DisclosureGroup("Use another controller") { connectBox }.font(.caption)
        } else {
            connectBox
        }
    }

    private var connectBox: some View {
        VStack(alignment: .leading) {
            Text("On the controller, click Copy helper command, and paste it here.").font(.caption)
            TextField("curl -fsSk --pinnedpubkey …", text: $pasted, axis: .vertical).lineLimit(3)
            Button("Connect") {
                Task {
                    model.stop()
                    await model.connect(pasted)
                    pasted = ""
                }
            }
            .disabled(pasted.isEmpty)
        }
    }

    @ViewBuilder private var models: some View {
        Text("Models on this Mac").font(.subheadline.bold())
        if let ms = model.status?.Models, !ms.isEmpty {
            ForEach(ms) { m in
                HStack {
                    VStack(alignment: .leading) {
                        Text(m.Name).font(.caption)
                        Text(gigabytes(m.Bytes)).font(.caption).foregroundStyle(.secondary)
                    }
                    Spacer()
                    if m.InUse {
                        Text("Loaded").font(.caption).foregroundStyle(.secondary)
                    } else {
                        Button("Remove…") { removing = m }.controlSize(.small)
                    }
                }
            }
        } else {
            Text("None").font(.caption).foregroundStyle(.secondary)
        }
    }
}
