import Foundation

public enum Proto {
    // of a bundle
    public static let version: UInt8 = 2
    // Of a session, in its open block. Before 3 a notary was sent the session's blocks themselves; since then it is
    // told only their hashes. Both can be checked, only the newer is made.
    public static let sessionVersion: UInt8 = 3
    public static let oldestSession: UInt8 = 2
    public static let modeUndeclared: UInt8 = 0
    public static let modeDirect: UInt8 = 1
    public static let modeReflected: UInt8 = 2
    // a projector lights the scene; two fixed cameras beside it film it
    public static let modeProjected: UInt8 = 3
    public static let emitScreen: UInt8 = 1
    public static let emitQR: UInt8 = 2
    public static let emitTorch: UInt8 = 4
    public static let emitField: UInt8 = 8
    public static let emitActions: UInt8 = 16
    // the upper symbol is redrawn every slot; the lower keeps its text for as long as its colour
    public static let emitSteady: UInt8 = 32
    public static let minSlotMs: UInt32 = 16
    public static let minSegmentMs: UInt32 = 16
    static let blockTag = "boreal/2/block"
    static let entryTag = "boreal/3/entry"
}

public enum Kind: UInt8, CaseIterable, Sendable {
    case beacon = 1, tick, receipt, open, commit, close, slot

    public var name: String { String(describing: self) }
    static let byName = Dictionary(uniqueKeysWithValues: allCases.map { ($0.name, $0) })
}

public enum Rel {
    public static let prev: UInt8 = 1
    public static let session: UInt8 = 2
    public static let tick: UInt8 = 3
    public static let receipt: UInt8 = 4
    public static let beacon: UInt8 = 5
    public static let entry: UInt8 = 6
    public static let slot: UInt8 = 7
    public static let latest: UInt8 = 8
    public static let `init`: UInt8 = 16
    public static let video: UInt8 = 17
    public static let video2: UInt8 = 18
    public static let imu: UInt8 = 19
    public static let synthetic: UInt8 = 20
    public static let info: UInt8 = 21
    public static let depth: UInt8 = 22
    public static let init2: UInt8 = 23
    // relations at or above this value point at raw blocks
    public static let raw: UInt8 = 16

    static let names: [UInt8: String] = [
        prev: "prev", session: "session", tick: "tick", receipt: "receipt", beacon: "beacon", entry: "entry",
        slot: "slot", latest: "latest", `init`: "init", video: "video", video2: "video2", imu: "imu",
        synthetic: "synthetic", info: "info", depth: "depth", init2: "init2",
    ]
    static let byName = Dictionary(uniqueKeysWithValues: names.map { ($0.value, $0.key) })

    public static func name(_ r: UInt8) -> String? { names[r] }
}

public struct Link: Hashable, Sendable {
    public let rel: UInt8
    public let id: Hash32
    public let len: UInt64

    public init(_ rel: UInt8, _ id: Hash32, len: UInt64 = 0) {
        self.rel = rel
        self.id = id
        self.len = len
    }
}

public struct BeaconData: Equatable, Sendable {
    public var source: String
    public var value: [UInt8]

    var canon: [UInt8] {
        var e = Enc()
        e.str(source)
        e.bytes(value)
        return e.bytes
    }
}

public struct TickData: Equatable, Sendable {
    public var entropy: Hash32
    public var root: Hash32
    public var count: UInt32

    var canon: [UInt8] {
        var e = Enc()
        e.b32(entropy)
        e.b32(root)
        e.u32(count)
        return e.bytes
    }
}

public struct OpenData: Equatable, Sendable {
    public var version: UInt8
    public var mode: UInt8
    public var emitters: UInt8
    public var slotMs: UInt32
    public var segmentMs: UInt32
    public var nonce: Hash32
    public var device: String

    var canon: [UInt8] {
        var e = Enc()
        e.u8(version)
        e.u8(mode)
        e.u8(emitters)
        e.u32(slotMs)
        e.u32(segmentMs)
        e.b32(nonce)
        e.str(device)
        return e.bytes
    }
}

public struct ProtoError: Error, CustomStringConvertible, Equatable {
    public let description: String
    public init(_ d: String) { description = d }
}

// `data` holds the canonical bytes; the typed accessors are views over it.
public struct Block: Equatable, Sendable {
    public var kind: UInt8
    public var author: Hash32
    public var seq: UInt64
    public var timeMs: UInt64
    public var links: [Link]
    public var data: [UInt8]

    init(unchecked kind: UInt8, author: Hash32, seq: UInt64, timeMs: UInt64, links: [Link], data: [UInt8]) {
        self.kind = kind
        self.author = author
        self.seq = seq
        self.timeMs = timeMs
        self.links = links
        self.data = data
    }

    // Sorts the links, so nothing a caller does about ordering reaches the id.
    public init(_ kind: Kind, author: Hash32, seq: UInt64, timeMs: UInt64, links: [Link], data: [UInt8] = []) {
        var sorted = links.sorted { ($0.rel, $0.id, $0.len) < ($1.rel, $1.id, $1.len) }
        var i = 1
        while i < sorted.count {
            if sorted[i].rel == sorted[i - 1].rel, sorted[i].id == sorted[i - 1].id { sorted.remove(at: i) } else { i += 1 }
        }
        self.init(unchecked: kind.rawValue, author: author, seq: seq, timeMs: timeMs, links: sorted, data: data)
    }

    public static func beacon(source: String, seq: UInt64, value: [UInt8]) -> Block {
        Block(.beacon, author: .zero, seq: seq, timeMs: 0, links: [], data: BeaconData(source: source, value: value).canon)
    }

    public static func open(author: Hash32, timeMs: UInt64, ticks: [Hash32], data: OpenData) -> Block {
        Block(.open, author: author, seq: 0, timeMs: timeMs, links: ticks.map { Link(Rel.tick, $0) }, data: data.canon)
    }

    // `prev` is the slot before, or the session's open block for slot 0
    public static func slot(author: Hash32, seq: UInt64, timeMs: UInt64, prev: Hash32, mixed: [Link]) -> Block {
        Block(.slot, author: author, seq: seq, timeMs: timeMs, links: mixed + [Link(Rel.prev, prev)])
    }

    public static func commit(author: Hash32, seq: UInt64, timeMs: UInt64, prev: Hash32, session: Hash32, slots: [Hash32], raw: [Link], tStartMs: UInt64) -> Block {
        var e = Enc()
        e.u64(tStartMs)
        let links = [Link(Rel.prev, prev), Link(Rel.session, session)] + slots.map { Link(Rel.slot, $0) } + raw
        return Block(.commit, author: author, seq: seq, timeMs: timeMs, links: links, data: e.bytes)
    }

    public static func close(author: Hash32, seq: UInt64, timeMs: UInt64, prev: Hash32, session: Hash32) -> Block {
        Block(.close, author: author, seq: seq, timeMs: timeMs, links: [Link(Rel.prev, prev), Link(Rel.session, session)])
    }

    public var canon: [UInt8] {
        var e = Enc(capacity: 57 + 41 * links.count + data.count)
        e.u8(kind)
        e.b32(author)
        e.u64(seq)
        e.u64(timeMs)
        e.links(links)
        e.bytes(data)
        return e.bytes
    }

    public var id: Hash32 { DH(Proto.blockTag, canon) }

    // What the session key signs and a receipt is for: the entry a notary was sent about this block, in a session
    // from before there were entries the block itself. `id` is this block's own.
    func told(_ sessionVersion: UInt8, id: Hash32) -> Hash32 {
        sessionVersion < 3 ? id : Entry.id(author: author, seq: seq, hash: id)
    }

    // of a session's chain, the blocks the notaries are told of
    var isSessionKind: Bool { isKind(.open) || isKind(.commit) || isKind(.close) }

    public var kindName: String { Kind(rawValue: kind)?.name ?? "unknown" }
    public func isKind(_ k: Kind) -> Bool { kind == k.rawValue }
    public func link(_ rel: UInt8) -> Hash32? { links.first { $0.rel == rel }?.id }
    public func links(_ rel: UInt8) -> [Hash32] { links.compactMap { $0.rel == rel ? $0.id : nil } }
    public var rawLinks: [Link] { links.filter { $0.rel >= Rel.raw } }
    public var isSignedKind: Bool { !isKind(.beacon) && !isKind(.slot) }

    public var beaconData: BeaconData? {
        guard isKind(.beacon) else { return nil }
        var d = Dec(data)
        guard let source = d.str(), let value = d.bytes(), d.left == 0 else { return nil }
        return BeaconData(source: source, value: value)
    }

    public var tickData: TickData? {
        guard isKind(.tick) else { return nil }
        var d = Dec(data)
        guard let entropy = d.b32(), let root = d.b32(), let count = d.u32(), d.left == 0 else { return nil }
        return TickData(entropy: entropy, root: root, count: count)
    }

    public var openData: OpenData? {
        guard isKind(.open) else { return nil }
        var d = Dec(data)
        guard let version = d.u8(), let mode = d.u8(), let emitters = d.u8(), let slotMs = d.u32(), let segmentMs = d.u32(),
              let nonce = d.b32(), let device = d.str(), d.left == 0 else { return nil }
        return OpenData(version: version, mode: mode, emitters: emitters, slotMs: slotMs, segmentMs: segmentMs, nonce: nonce, device: device)
    }

    public var tStartMs: UInt64? {
        guard isKind(.commit) else { return nil }
        var d = Dec(data)
        guard let t = d.u64(), d.left == 0 else { return nil }
        return t
    }

    private var hasCanonicalData: Bool {
        switch Kind(rawValue: kind) {
        case .beacon: return beaconData != nil
        case .tick: return tickData != nil
        case .open: return openData != nil
        case .commit: return tStartMs != nil
        // a receipt's salt, which those from before 2026-12-26 lack
        case .receipt: return data.isEmpty || data.count == 32
        case .slot, .close: return data.isEmpty
        case nil: return false
        }
    }

    private static let slotLinks: Set<UInt8> = [Rel.prev, Rel.tick, Rel.receipt, Rel.beacon, Rel.latest]
    private static let tickLinks: Set<UInt8> = [Rel.prev, Rel.beacon, Rel.tick]
    private static let commitLinks: Set<UInt8> = [
        Rel.prev, Rel.session, Rel.slot, Rel.`init`, Rel.video, Rel.video2, Rel.imu, Rel.synthetic, Rel.info, Rel.depth, Rel.init2,
    ]

    // Well-formedness of one block on its own: link order and the shape its kind allows.
    // Says nothing about signatures or what the links point at. Returns what is wrong.
    public func problem() -> String? {
        for i in links.indices.dropFirst() where (links[i - 1].rel, links[i - 1].id) >= (links[i].rel, links[i].id) {
            return "links are not sorted by (rel, id) without duplicates"
        }
        for l in links {
            if Rel.name(l.rel) == nil { return "unknown link relation \(l.rel)" }
            if l.rel < Rel.raw, l.len != 0 { return "a link to a structured block has a length" }
        }
        guard hasCanonicalData else {
            return Kind(rawValue: kind).map { "data is not a canonical \($0.name)" } ?? "unknown kind \(kind)"
        }
        func count(_ rel: UInt8) -> Int { links.reduce(0) { $0 + ($1.rel == rel ? 1 : 0) } }
        func only(_ allowed: Set<UInt8>) -> Bool { links.allSatisfy { allowed.contains($0.rel) } }
        let shape: Bool
        switch Kind(rawValue: kind)! {
        case .beacon:
            // a timestamp service's answer names the one tick it covers; nothing else links
            let covers = Timestamp.isService(beaconData?.source ?? "") ? 1 : 0
            shape = author == .zero && timeMs == 0 && links.count == covers && count(Rel.tick) == covers
        case .tick: shape = only(Self.tickLinks) && count(Rel.prev) == (seq > 0 ? 1 : 0)
        case .receipt: shape = links.count == 2 && count(Rel.entry) == 1 && count(Rel.tick) == 1
        case .open: shape = seq == 0 && !links.isEmpty && only([Rel.tick])
        case .slot: shape = only(Self.slotLinks) && count(Rel.prev) == 1
        case .commit: shape = seq >= 1 && only(Self.commitLinks) && count(Rel.prev) == 1 && count(Rel.session) == 1
        case .close: shape = seq >= 1 && links.count == 2 && count(Rel.prev) == 1 && count(Rel.session) == 1
        }
        if !shape { return "header or links are not those of a \(kindName)" }
        if !isKind(.beacon), author == .zero { return "a \(kindName) needs an author" }
        return nil
    }

    public static func decode(_ bytes: [UInt8]) throws -> Block {
        var d = Dec(bytes)
        let bad = ProtoError("not a canonical block encoding")
        guard let kind = d.u8(), let author = d.b32(), let seq = d.u64(), let timeMs = d.u64(), let n = d.u32(),
              // 41 bytes per link: refuse a count the input cannot hold
              Int(n) <= d.left / 41 else { throw bad }
        var links = [Link]()
        for _ in 0..<n {
            guard let rel = d.u8(), let id = d.b32(), let len = d.u64() else { throw bad }
            links.append(Link(rel, id, len: len))
        }
        guard let data = d.bytes(), d.left == 0 else { throw bad }
        let b = Block(unchecked: kind, author: author, seq: seq, timeMs: timeMs, links: links, data: data)
        if let why = b.problem() { throw ProtoError(why) }
        return b
    }
}

public struct Signed: Equatable, Sendable {
    public let block: Block
    public let sig: Sig?
    // computed once: hashing the same block again is the hot path's easiest saving
    public let id: Hash32

    public init(_ block: Block, sig: Sig? = nil) {
        self.block = block
        self.sig = sig
        id = block.id
    }

    public init(signing block: Block, with key: Keypair) {
        self.block = block
        id = block.id
        sig = key.sign(id)
    }

    // A session block with the signature that goes to the notaries, and what they are sent about it.
    static func telling(_ block: Block, with key: Keypair) -> (block: Signed, entry: Entry) {
        let e = Entry(signing: block.id, seq: block.seq, with: key)
        return (Signed(block, sig: e.sig), e)
    }

    // Well formed, and signed by its author if its kind is signed. A signature on an
    // unsigned kind is not ignored: it has to verify too.
    public func problem() -> String? { problem(signed: id) }

    // The same for a block of a session.
    public func problem(sessionVersion: UInt8) -> String? {
        problem(signed: block.isSessionKind ? block.told(sessionVersion, id: id) : id)
    }

    private func problem(signed: Hash32) -> String? {
        if let why = block.problem() { return why }
        if let sig { return verifySig(block.author, signed, sig) ? nil : "signature does not verify against the author" }
        return block.isSignedKind ? "signature is missing" : nil
    }
}

// All a recorder sends a notary, over and over: this is the hash of the `seq`-th block I made. What kind of block it
// is and what is in it stays in the recording. The number is there so that a notary takes only one for each.
public struct Entry: Equatable, Sendable {
    // the session's key
    public let author: Hash32
    public let seq: UInt64
    public let hash: Hash32
    public let sig: Sig
    public let id: Hash32

    public init(signing hash: Hash32, seq: UInt64, with key: Keypair) {
        author = key.publicKey
        self.seq = seq
        self.hash = hash
        id = Self.id(author: author, seq: seq, hash: hash)
        sig = key.sign(id)
    }

    static func id(author: Hash32, seq: UInt64, hash: Hash32) -> Hash32 {
        var e = Enc(capacity: 72)
        e.b32(author)
        e.u64(seq)
        e.b32(hash)
        return DH(Proto.entryTag, e.bytes)
    }

    public var json: String {
        "{\"author\":\"\(author.hex)\",\"seq\":\(seq),\"hash\":\"\(hash.hex)\",\"sig\":\"\(sig.hex)\"}"
    }
}
