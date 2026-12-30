import Foundation

public struct Manifest: Codable, Sendable {
    public var version: UInt8
    public var open: Signed<SessionOpen>
    public var commits: [Signed<Commit>]
    public var close: Signed<SessionClose>?
    public var receipts: [Signed<Receipt>]
    public var ticks: [Signed<Tick>]
    public var parts: [String: String]

    public init(version: UInt8 = Proto.version, open: Signed<SessionOpen>, commits: [Signed<Commit>] = [], close: Signed<SessionClose>? = nil, receipts: [Signed<Receipt>] = [], ticks: [Signed<Tick>] = [], parts: [String: String] = [:]) {
        self.version = version
        self.open = open
        self.commits = commits
        self.close = close
        self.receipts = receipts
        self.ticks = ticks
        self.parts = parts
    }

    enum CodingKeys: String, CodingKey {
        case version, open, commits, close, receipts, ticks, parts
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        version = try c.decode(UInt8.self, forKey: .version)
        open = try c.decode(Signed<SessionOpen>.self, forKey: .open)
        commits = try c.decode([Signed<Commit>].self, forKey: .commits)
        close = try c.decodeIfPresent(Signed<SessionClose>.self, forKey: .close)
        receipts = try c.decode([Signed<Receipt>].self, forKey: .receipts)
        ticks = try c.decode([Signed<Tick>].self, forKey: .ticks)
        parts = try c.decode([String: String].self, forKey: .parts)
    }

    // serde writes an absent close as null, so do the same
    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(version, forKey: .version)
        try c.encode(open, forKey: .open)
        try c.encode(commits, forKey: .commits)
        try c.encode(close, forKey: .close)
        try c.encode(receipts, forKey: .receipts)
        try c.encode(ticks, forKey: .ticks)
        try c.encode(parts, forKey: .parts)
    }

    public static func load(dir: URL) throws -> Manifest {
        try AlethesJSON.decode(Manifest.self, from: Data(contentsOf: dir.appendingPathComponent("manifest.json")))
    }

    public func save(dir: URL) throws {
        try FileManager.default.createDirectory(at: dir.appendingPathComponent("parts"), withIntermediateDirectories: true)
        try AlethesJSON.encode(self, pretty: true).write(to: dir.appendingPathComponent("manifest.json"), options: .atomic)
    }

    public var sessionId: Hash32 { open.id }

    public struct EntryRef: Sendable {
        public let name: String
        public let id: Hash32
        // -1 for the open, i for commit i, commits.count for the close
        public let order: Int
    }

    public var entries: [EntryRef] {
        var out = [EntryRef(name: "open", id: open.id, order: -1)]
        for c in commits {
            out.append(EntryRef(name: "commit \(c.body.index)", id: c.id, order: Int(c.body.index)))
        }
        if let close {
            out.append(EntryRef(name: "close", id: close.id, order: commits.count))
        }
        return out
    }
}

public struct InclusionProof: Codable, Sendable {
    public var tick: Signed<Tick>
    public var index: UInt64
    public var count: UInt64
    public var proof: [Hash32]

    public init(tick: Signed<Tick>, index: UInt64, count: UInt64, proof: [Hash32]) {
        self.tick = tick
        self.index = index
        self.count = count
        self.proof = proof
    }

    // the receipt id is a leaf of the tick that follows the one the receipt names
    public func verifies(for receipt: Signed<Receipt>) -> Bool {
        let t = tick.body
        guard t.witness == receipt.body.witness, tick.verify(t.witness) else { return false }
        guard t.seq == receipt.body.tickSeq + 1, t.prev == receipt.body.tickId else { return false }
        guard UInt64(t.count) == count, count <= UInt64(Int32.max) else { return false }
        return Merkle.verify(id: receipt.id, index: Int(index), count: Int(count), path: proof, root: t.root)
    }
}

// App-side notes kept next to manifest.json. Not part of the protocol and never read by the Rust verifier.
public struct Sidecar: Codable, Sendable {
    public struct WitnessNote: Codable, Sendable {
        public var key: Hash32
        public var url: String

        public init(key: Hash32, url: String) {
            self.key = key
            self.url = url
        }
    }

    public var witnesses: [WitnessNote]
    // receipt id (hex) to the proof that the witness logged it
    public var inclusion: [String: InclusionProof]
    public var createdMs: UInt64
    public var closedMs: UInt64?
    public var notes: [String]

    public init(witnesses: [WitnessNote] = [], inclusion: [String: InclusionProof] = [:], createdMs: UInt64 = nowMs(), closedMs: UInt64? = nil, notes: [String] = []) {
        self.witnesses = witnesses
        self.inclusion = inclusion
        self.createdMs = createdMs
        self.closedMs = closedMs
        self.notes = notes
    }

    enum CodingKeys: String, CodingKey {
        case witnesses, inclusion, notes
        case createdMs = "created_ms"
        case closedMs = "closed_ms"
    }

    public static let fileName = "session.json"

    public static func load(dir: URL) -> Sidecar? {
        guard let data = try? Data(contentsOf: dir.appendingPathComponent(fileName)) else { return nil }
        return try? AlethesJSON.decode(Sidecar.self, from: data)
    }

    public func save(dir: URL) throws {
        try AlethesJSON.encode(self, pretty: true).write(to: dir.appendingPathComponent(Sidecar.fileName), options: .atomic)
    }
}
