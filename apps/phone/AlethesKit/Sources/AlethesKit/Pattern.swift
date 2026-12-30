import Foundation

public struct Pattern: Codable, Equatable, Sendable {
    public var seed: Hash32
    public var colorIndex: UInt8
    public var colorName: String
    public var rgb: [UInt8]
    public var torchIndex: UInt8
    public var torchLevel: Double
    // text of the upper QR symbol, then of the lower one
    public var qr: String
    public var qr2: String

    enum CodingKeys: String, CodingKey {
        case seed, rgb, qr, qr2
        case colorIndex = "color_index"
        case colorName = "color_name"
        case torchIndex = "torch_index"
        case torchLevel = "torch_level"
    }

    public static let palette: [(name: String, rgb: [UInt8])] = [
        ("white", [255, 255, 255]),
        ("amber", [255, 214, 102]),
        ("green", [102, 255, 153]),
        ("cyan", [102, 230, 255]),
        ("blue", [128, 170, 255]),
        ("violet", [204, 153, 255]),
        ("pink", [255, 153, 221]),
        ("orange", [255, 178, 128]),
    ]
    public static let torchLevels: [Double] = [0.0, 0.33, 0.66, 1.0]

    // t_ms is excluded: a freely chosen field would let the prover grind the seed
    public static func slotSeed(session: Hash32, slot: Slot) -> Hash32 {
        var e = Enc()
        e.b32(session)
        e.u32(slot.index)
        e.list(slot.ticks)
        e.list(slot.receipts)
        e.list(slot.beacons)
        return DH("boreal/v1/slot", e.bytes)
    }

    // `which` 0 is the upper symbol and 1 the lower; each carries its own 8 bytes of the seed.
    public static func qrPayload(session: Hash32, index: UInt32, seed: Hash32, which: Int = 0) -> String {
        var raw = [UInt8]()
        raw.append(contentsOf: session.bytes[0..<4])
        raw.append(UInt8((index >> 16) & 0xff))
        raw.append(UInt8((index >> 8) & 0xff))
        raw.append(UInt8(index & 0xff))
        raw.append(contentsOf: seed.bytes[(2 + 8 * which)..<(10 + 8 * which)])
        return base32(raw)
    }

    // RFC 4648, no padding; input length must be a multiple of 5
    public static func base32(_ raw: [UInt8]) -> String {
        let alphabet = Array("ABCDEFGHIJKLMNOPQRSTUVWXYZ234567".utf8)
        var out = [UInt8]()
        for start in stride(from: 0, to: raw.count - raw.count % 5, by: 5) {
            var v: UInt64 = 0
            for b in raw[start..<start + 5] {
                v = v << 8 | UInt64(b)
            }
            for i in (0..<8).reversed() {
                out.append(alphabet[Int((v >> (UInt64(i) * 5)) & 31)])
            }
        }
        return String(decoding: out, as: UTF8.self)
    }

    public init(session: Hash32, slot: Slot) {
        let seed = Pattern.slotSeed(session: session, slot: slot)
        self.seed = seed
        colorIndex = seed.bytes[0] & 7
        colorName = Pattern.palette[Int(colorIndex)].name
        rgb = Pattern.palette[Int(colorIndex)].rgb
        torchIndex = seed.bytes[1] & 3
        torchLevel = Pattern.torchLevels[Int(torchIndex)]
        qr = Pattern.qrPayload(session: session, index: slot.index, seed: seed, which: 0)
        qr2 = Pattern.qrPayload(session: session, index: slot.index, seed: seed, which: 1)
    }
}

public enum Synthetic {
    public static func media(seeds: [(UInt32, Hash32)], padding: [UInt8]) -> [UInt8] {
        var out = Array("BSYN".utf8)
        var e = Enc()
        e.u32(UInt32(seeds.count))
        for (index, seed) in seeds {
            e.u32(index)
            e.b32(seed)
        }
        out.append(contentsOf: e.bytes)
        out.append(contentsOf: padding)
        return out
    }

    public static func parse(_ data: [UInt8]) -> [(UInt32, Hash32)]? {
        guard data.count >= 8, Array(data[0..<4]) == Array("BSYN".utf8) else { return nil }
        let n = Int(UInt32(data[4]) << 24 | UInt32(data[5]) << 16 | UInt32(data[6]) << 8 | UInt32(data[7]))
        guard n <= (data.count - 8) / 36 else { return nil }
        var out = [(UInt32, Hash32)]()
        for i in 0..<n {
            let o = 8 + i * 36
            let index = UInt32(data[o]) << 24 | UInt32(data[o + 1]) << 16 | UInt32(data[o + 2]) << 8 | UInt32(data[o + 3])
            out.append((index, Hash32(unchecked: Array(data[o + 4..<o + 36]))))
        }
        return out
    }
}
