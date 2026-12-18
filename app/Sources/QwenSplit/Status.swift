import Foundation

// The JSON of `qwensplit status`. qwensplit/status.go is the source; keep the names the same.

struct MacInfo: Decodable {
    var Chip: String
    var MacOS: String
    var TotalMiB: Int
    var FreePct: Int
}

struct Share: Decodable {
    var Bits: Int
    var Layer: Int
}

struct HelperLive: Decodable, Identifiable {
    var Mac: MacInfo
    var At: String
    var Layer: Int
    var End: Int
    var id: Int { Layer }
}

struct Live: Decodable {
    var Role: String?
    var Doing: String
    var Share: Share?
    var Chat: String?
    var Command: String?
    var Helpers: [HelperLive]? // in the order of the chain (MLXASM-6)
    var Controller: String?
    var PairCode: String?
}

struct Pending: Decodable, Identifiable {
    var Code: String
    var From: String
    var MinutesLeft: Int
    var id: String { Code }
}

struct Peer: Decodable, Identifiable {
    var Pin: String
    var From: String
    var Since: String
    var id: String { Pin }
}

struct ModelOnDisk: Decodable, Identifiable {
    var id: String // what `qwensplit remove` takes
    var Name: String
    var Bytes: Int64
    var InUse: Bool
    enum CodingKeys: String, CodingKey { case id = "ID", Name, Bytes, InUse }
}

struct MacStatus: Decodable {
    var Mac: MacInfo
    var BudgetMiB: Int
    var Controller: Live?
    var Helper: Live?
    var Pending: [Pending]
    var Peers: [Peer]
    var Models: [ModelOnDisk]
    var Launcher: Bool
}

func gigabytes(_ bytes: Int64) -> String {
    String(format: "%.1f GB", Double(bytes) / 1e9)
}

func gib(_ mib: Int) -> String {
    String(format: "%.0f GB", Double(mib) / 1024)
}
