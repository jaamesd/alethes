import Foundation

// Upper fields describe the upper half of the screen, lower ones the lower half.
public struct Pattern: Equatable, Sendable {
    public static let palette: [(name: String, rgb: [UInt8])] = [
        ("sky", [0, 228, 248]), ("green", [0, 240, 48]), ("mint", [120, 225, 184]), ("lavender", [184, 210, 248]),
        ("lime", [184, 222, 0]), ("sand", [216, 207, 184]), ("pink", [248, 186, 240]), ("amber", [248, 198, 72]),
    ]
    public static let torchLevels: [Double] = [0, 0.1, 0.2, 0.4]
    // what the person can be asked to do; left and right are their own
    public static let actions = [
        "wink left", "wink right", "touch nose", "touch left cheek", "touch right cheek", "touch chin", "touch forehead",
        "touch left ear", "touch right ear", "cover left eye", "cover right eye", "turn left", "turn right", "look up", "look down", "open mouth",
    ]
    // an action stays for at least this long: time to take it in, do it and stop
    public static let actionMs: UInt32 = 3000
    static let seedTag = "boreal/2/seed"
    // colour and torch hold for at least this long, however fast the slots run
    public static let flashMs: UInt32 = 200

    public var seed: Hash32
    public var upperIndex: UInt8
    public var lowerIndex: UInt8
    public var torchIndex: UInt8
    public var qr: String
    // which symbol the text is drawn on: 0 upper, 1 lower
    public var symbol: UInt8

    public var upperRGB: [UInt8] { Self.palette[Int(upperIndex)].rgb }
    public var lowerRGB: [UInt8] { Self.palette[Int(lowerIndex)].rgb }
    public var upperName: String { Self.palette[Int(upperIndex)].name }
    public var lowerName: String { Self.palette[Int(lowerIndex)].name }
    public var torchLevel: Double { Self.torchLevels[Int(torchIndex)] }

    // MARK: cadence

    public static func epochLength(slotMs: UInt32) -> UInt64 {
        let s = max(slotMs, 1)
        return UInt64(max(1, (flashMs + s - 1) / s))
    }

    // The slot whose seed sets the upper colour and torch level shown during slot `seq`.
    public static func epoch(_ seq: UInt64, slotMs: UInt32) -> UInt64 { seq - seq % epochLength(slotMs: slotMs) }

    // The slot whose seed sets the lower colour: half an epoch out of step with the upper.
    public static func epoch2(_ seq: UInt64, slotMs: UInt32) -> UInt64 {
        let m = epochLength(slotMs: slotMs) / 2
        return seq < m ? 0 : epoch(seq - m, slotMs: slotMs) + m
    }

    // Whether slot `seq` asks for an action; it is asked for until the next such slot.
    public static func asks(_ seq: UInt64, slotMs: UInt32) -> Bool {
        let s = max(slotMs, 1)
        return seq % UInt64((actionMs + s - 1) / s) == 0
    }

    // The action a slot with this seed asks for, as a place in `actions`.
    public static func action(_ seed: Hash32) -> Int { Int(DH("boreal/2/action", Array(seed.bytes))[0] & 15) }

    // MARK: seed

    static func isMixed(_ rel: UInt8) -> Bool { rel == Rel.tick || rel == Rel.receipt || rel == Rel.beacon || rel == Rel.latest }

    public static func mixedLinks(_ slot: Block) -> [Link] { slot.links.filter { isMixed($0.rel) } }

    // `mixed` must be in block order. A slot's time and prev link are left out on purpose:
    // a freely chosen field would let the recorder grind the seed.
    public static func seed(prev: Hash32, seq: UInt64, mixed: [Link]) -> Hash32 {
        var e = Enc(capacity: 44 + 41 * mixed.count)
        e.b32(prev)
        e.u64(seq)
        e.links(mixed)
        return DH(seedTag, e.bytes)
    }

    // The running mix over `slots`, which must be in slot order from slot 0.
    public static func own(session: Hash32, slots: [Block]) -> [Pattern] {
        var prev = session
        return slots.map { s in
            prev = seed(prev: prev, seq: s.seq, mixed: mixedLinks(s))
            return Pattern(session: session, seq: s.seq, seed: prev)
        }
    }

    // MARK: derivation

    private static let alphabet = Array("ABCDEFGHIJKLMNOPQRSTUVWXYZ234567".utf8)

    public static func qrText(session: Hash32, seq: UInt64, seed: Hash32) -> String { text(session, seq, seed, 2) }

    // The text a slot puts on the lower symbol with `Proto.emitSteady`, where the upper has its other one.
    public static func heldText(session: Hash32, seq: UInt64, seed: Hash32) -> String { text(session, seq, seed, 10) }

    private static func text(_ session: Hash32, _ seq: UInt64, _ seed: Hash32, _ from: Int) -> String {
        var raw = [UInt8]()
        raw.reserveCapacity(15)
        for i in 0..<4 { raw.append(session[i]) }
        for shift in [16, 8, 0] as [UInt64] { raw.append(UInt8(truncatingIfNeeded: seq >> shift)) }
        for i in from..<from + 8 { raw.append(seed[i]) }
        var out = [UInt8]()
        out.reserveCapacity(24)
        for g in stride(from: 0, to: 15, by: 5) {
            let v = raw[g..<g + 5].reduce(UInt64(0)) { $0 << 8 | UInt64($1) }
            for i in (0..<8).reversed() { out.append(alphabet[Int(v >> UInt64(i * 5)) & 31]) }
        }
        return String(decoding: out, as: UTF8.self)
    }

    init(seed: Hash32, upperIndex: UInt8, lowerIndex: UInt8, torchIndex: UInt8, qr: String, symbol: UInt8) {
        self.seed = seed
        self.upperIndex = upperIndex
        self.lowerIndex = lowerIndex
        self.torchIndex = torchIndex
        self.qr = qr
        self.symbol = symbol
    }

    // What a slot's own seed derives, before any epoch holds a colour.
    public init(session: Hash32, seq: UInt64, seed: Hash32) {
        self.init(seed: seed, upperIndex: seed[0] & 7, lowerIndex: (seed[0] >> 3) & 7, torchIndex: seed[1] & 3,
                  qr: Self.qrText(session: session, seq: seq, seed: seed), symbol: UInt8(seq & 1))
    }

    // What is on screen: colour and torch held from other slots, seed and QR text the slot's own.
    public func shown(upper: Pattern, lower: Pattern) -> Pattern {
        Pattern(seed: seed, upperIndex: upper.upperIndex, lowerIndex: lower.lowerIndex, torchIndex: upper.torchIndex, qr: qr, symbol: symbol)
    }

    // MARK: reference-client media

    public static func parseSynthetic(_ data: [UInt8]) -> [(UInt32, Hash32)]? {
        guard data.count >= 8, data[..<4].elementsEqual("BSYN".utf8) else { return nil }
        var d = Dec(Array(data[4...]))
        guard let n = d.u32(), Int(n) <= d.left / 36 else { return nil }
        return (0..<n).map { _ in (d.u32()!, d.b32()!) }
    }
}
