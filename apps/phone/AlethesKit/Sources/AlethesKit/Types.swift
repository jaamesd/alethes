import Foundation

public enum Proto {
    public static let version: UInt8 = 1
    public static let modeFace: UInt8 = 1
    public static let modeMirror: UInt8 = 2
    public static let emitScreen: UInt8 = 1
    public static let emitQR: UInt8 = 2
    public static let emitTorch: UInt8 = 4

    public static let anchorTick: UInt8 = 1
    public static let anchorDrand: UInt8 = 2
    public static let anchorNist: UInt8 = 3
    public static let anchorBitcoin: UInt8 = 4

    public static let partInit: UInt8 = 0
    public static let partVideo: UInt8 = 1
    public static let partVideo2: UInt8 = 2
    public static let partIMU: UInt8 = 3
    public static let partSynthetic: UInt8 = 4

    public static let drandQuicknet = "52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971"

    // limits the witness enforces on entries
    public static let maxSlotsPerCommit = 64
    public static let maxPartsPerCommit = 16
    public static let maxTicksPerSlot = 16
    public static let maxReceiptsPerSlot = 16
    public static let maxBeaconsPerSlot = 8
    public static let maxDeviceBytes = 256
    public static let minSlotMs: UInt32 = 400
}

public struct Anchor: Canon, Codable, Hashable, Sendable {
    public var kind: UInt8
    public var source: String
    public var index: UInt64
    public var value: HexBytes

    public init(kind: UInt8, source: String, index: UInt64, value: HexBytes) {
        self.kind = kind
        self.source = source
        self.index = index
        self.value = value
    }

    public func enc(_ e: inout Enc) {
        e.u8(kind)
        e.str(source)
        e.u64(index)
        e.bytes(value.bytes)
    }
}

public struct TickRef: Canon, Codable, Hashable, Sendable {
    public var witness: Hash32
    public var seq: UInt64
    public var id: Hash32

    public init(witness: Hash32, seq: UInt64, id: Hash32) {
        self.witness = witness
        self.seq = seq
        self.id = id
    }

    public func enc(_ e: inout Enc) {
        e.b32(witness)
        e.u64(seq)
        e.b32(id)
    }
}

public struct Tick: AlethesObject, Sendable {
    public static let tag = "boreal/v1/tick"

    public var witness: Hash32
    public var seq: UInt64
    public var timeMs: UInt64
    public var prev: Hash32
    public var entropy: Hash32
    public var anchors: [Anchor]
    public var root: Hash32
    public var count: UInt32

    public init(witness: Hash32, seq: UInt64, timeMs: UInt64, prev: Hash32, entropy: Hash32, anchors: [Anchor], root: Hash32, count: UInt32) {
        self.witness = witness
        self.seq = seq
        self.timeMs = timeMs
        self.prev = prev
        self.entropy = entropy
        self.anchors = anchors
        self.root = root
        self.count = count
    }

    enum CodingKeys: String, CodingKey {
        case witness, seq, prev, entropy, anchors, root, count
        case timeMs = "time_ms"
    }

    public func enc(_ e: inout Enc) {
        e.b32(witness)
        e.u64(seq)
        e.u64(timeMs)
        e.b32(prev)
        e.b32(entropy)
        e.list(anchors)
        e.b32(root)
        e.u32(count)
    }
}

public extension Signed where T == Tick {
    var tickRef: TickRef { TickRef(witness: body.witness, seq: body.seq, id: id) }
}

public struct Receipt: AlethesObject, Sendable {
    public static let tag = "boreal/v1/receipt"

    public var witness: Hash32
    public var entry: Hash32
    public var recvTimeMs: UInt64
    public var tickSeq: UInt64
    public var tickId: Hash32

    public init(witness: Hash32, entry: Hash32, recvTimeMs: UInt64, tickSeq: UInt64, tickId: Hash32) {
        self.witness = witness
        self.entry = entry
        self.recvTimeMs = recvTimeMs
        self.tickSeq = tickSeq
        self.tickId = tickId
    }

    enum CodingKeys: String, CodingKey {
        case witness, entry
        case recvTimeMs = "recv_time_ms"
        case tickSeq = "tick_seq"
        case tickId = "tick_id"
    }

    public func enc(_ e: inout Enc) {
        e.b32(witness)
        e.b32(entry)
        e.u64(recvTimeMs)
        e.u64(tickSeq)
        e.b32(tickId)
    }
}

public struct SessionOpen: AlethesObject, Sendable {
    public static let tag = "boreal/v1/open"

    public var version: UInt8
    public var sessionPk: Hash32
    public var mode: UInt8
    public var emitters: UInt8
    public var slotMs: UInt32
    public var segmentMs: UInt32
    public var nonce: Hash32
    public var clientTimeMs: UInt64
    public var device: String
    public var ticks: [TickRef]

    public init(version: UInt8 = Proto.version, sessionPk: Hash32, mode: UInt8, emitters: UInt8, slotMs: UInt32, segmentMs: UInt32, nonce: Hash32, clientTimeMs: UInt64, device: String, ticks: [TickRef]) {
        self.version = version
        self.sessionPk = sessionPk
        self.mode = mode
        self.emitters = emitters
        self.slotMs = slotMs
        self.segmentMs = segmentMs
        self.nonce = nonce
        self.clientTimeMs = clientTimeMs
        self.device = device
        self.ticks = ticks
    }

    enum CodingKeys: String, CodingKey {
        case version, mode, emitters, nonce, device, ticks
        case sessionPk = "session_pk"
        case slotMs = "slot_ms"
        case segmentMs = "segment_ms"
        case clientTimeMs = "client_time_ms"
    }

    public func enc(_ e: inout Enc) {
        e.u8(version)
        e.b32(sessionPk)
        e.u8(mode)
        e.u8(emitters)
        e.u32(slotMs)
        e.u32(segmentMs)
        e.b32(nonce)
        e.u64(clientTimeMs)
        e.str(device)
        e.list(ticks)
    }
}

public struct Slot: Canon, Codable, Hashable, Sendable {
    public var index: UInt32
    public var tMs: UInt64
    public var ticks: [TickRef]
    public var receipts: [Hash32]
    public var beacons: [Anchor]

    public init(index: UInt32, tMs: UInt64, ticks: [TickRef], receipts: [Hash32], beacons: [Anchor]) {
        self.index = index
        self.tMs = tMs
        self.ticks = ticks
        self.receipts = receipts
        self.beacons = beacons
    }

    enum CodingKeys: String, CodingKey {
        case index, ticks, receipts, beacons
        case tMs = "t_ms"
    }

    public func enc(_ e: inout Enc) {
        e.u32(index)
        e.u64(tMs)
        e.list(ticks)
        e.list(receipts)
        e.list(beacons)
    }
}

public struct Part: Canon, Codable, Hashable, Sendable {
    public var kind: UInt8
    public var hash: Hash32
    public var len: UInt64

    public init(kind: UInt8, hash: Hash32, len: UInt64) {
        self.kind = kind
        self.hash = hash
        self.len = len
    }

    public func enc(_ e: inout Enc) {
        e.u8(kind)
        e.b32(hash)
        e.u64(len)
    }
}

public struct Commit: AlethesObject, Sendable {
    public static let tag = "boreal/v1/commit"

    public var session: Hash32
    public var index: UInt32
    public var prev: Hash32
    public var tStartMs: UInt64
    public var tEndMs: UInt64
    public var parts: [Part]
    public var slots: [Slot]

    public init(session: Hash32, index: UInt32, prev: Hash32, tStartMs: UInt64, tEndMs: UInt64, parts: [Part], slots: [Slot]) {
        self.session = session
        self.index = index
        self.prev = prev
        self.tStartMs = tStartMs
        self.tEndMs = tEndMs
        self.parts = parts
        self.slots = slots
    }

    enum CodingKeys: String, CodingKey {
        case session, index, prev, parts, slots
        case tStartMs = "t_start_ms"
        case tEndMs = "t_end_ms"
    }

    public func enc(_ e: inout Enc) {
        e.b32(session)
        e.u32(index)
        e.b32(prev)
        e.u64(tStartMs)
        e.u64(tEndMs)
        e.list(parts)
        e.list(slots)
    }
}

public struct SessionClose: AlethesObject, Sendable {
    public static let tag = "boreal/v1/close"

    public var session: Hash32
    public var count: UInt32
    public var last: Hash32

    public init(session: Hash32, count: UInt32, last: Hash32) {
        self.session = session
        self.count = count
        self.last = last
    }

    public func enc(_ e: inout Enc) {
        e.b32(session)
        e.u32(count)
        e.b32(last)
    }
}

public enum Entry: Codable, Sendable {
    case open(Signed<SessionOpen>)
    case commit(Signed<Commit>)
    case close(Signed<SessionClose>)

    public var id: Hash32 {
        switch self {
        case .open(let o): return o.id
        case .commit(let c): return c.id
        case .close(let c): return c.id
        }
    }

    public var session: Hash32 {
        switch self {
        case .open(let o): return o.id
        case .commit(let c): return c.body.session
        case .close(let c): return c.body.session
        }
    }

    public var kind: String {
        switch self {
        case .open: return "open"
        case .commit: return "commit"
        case .close: return "close"
        }
    }

    enum CodingKeys: String, CodingKey {
        case kind, body, sig
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let kind = try c.decode(String.self, forKey: .kind)
        let sig = try c.decode(Sig.self, forKey: .sig)
        switch kind {
        case "open": self = .open(Signed(body: try c.decode(SessionOpen.self, forKey: .body), sig: sig))
        case "commit": self = .commit(Signed(body: try c.decode(Commit.self, forKey: .body), sig: sig))
        case "close": self = .close(Signed(body: try c.decode(SessionClose.self, forKey: .body), sig: sig))
        default:
            throw DecodingError.dataCorruptedError(forKey: .kind, in: c, debugDescription: "unknown entry kind \(kind)")
        }
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(kind, forKey: .kind)
        switch self {
        case .open(let o):
            try c.encode(o.body, forKey: .body)
            try c.encode(o.sig, forKey: .sig)
        case .commit(let o):
            try c.encode(o.body, forKey: .body)
            try c.encode(o.sig, forKey: .sig)
        case .close(let o):
            try c.encode(o.body, forKey: .body)
            try c.encode(o.sig, forKey: .sig)
        }
    }
}
