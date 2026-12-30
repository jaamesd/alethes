import Foundation

// What a projector throws for one slot (docs/PROTOCOL.md section 5, "Projected field"): pairs of
// cells of which one is lit, in patches of colour.
public struct Field: Equatable, Sendable {
    public static let cell = 8, columns = 240, rows = 135
    public static let width = cell * columns, height = cell * rows
    static let pairs = columns / 2, patchPairs = 8, patchRows = 15
    static let patchesAcross = pairs / patchPairs, patches = patchesAcross * (rows / patchRows)
    static let tag = "boreal/2/field"

    // one per pair, row by row: true lights the left cell
    public let left: [Bool]
    public let colours: [UInt8]

    // `seed` is the slot's own; `colourSeed` that of the slot whose colours it holds
    public init(seed: Hash32, colourSeed: Hash32) {
        let n = Self.pairs * Self.rows
        left = Array(Self.bits(seed, 0..<n))
        let c = Self.bits(colourSeed, n..<n + 3 * Self.patches)
        colours = (0..<Self.patches).map { p in (0..<3).reduce(0) { $0 << 1 | (c[c.startIndex + 3 * p + $1] ? 1 : 0) } }
    }

    private static func bits(_ seed: Hash32, _ range: Range<Int>) -> ArraySlice<Bool> {
        let first = range.lowerBound / 256, last = (range.upperBound + 255) / 256
        var out = [Bool]()
        out.reserveCapacity((last - first) * 256)
        for i in first..<last {
            var e = Enc(capacity: 36)
            e.b32(seed)
            e.u32(UInt32(i))
            let d = DH(tag, e.bytes)
            for b in 0..<32 { for k in (0..<8).reversed() { out.append(d[b] >> UInt8(k) & 1 == 1) } }
        }
        return out[(range.lowerBound - first * 256)..<(range.upperBound - first * 256)]
    }

    public func lit(_ column: Int, _ row: Int) -> Bool { left[row * Self.pairs + column / 2] == (column % 2 == 0) }

    public func colour(_ column: Int, _ row: Int) -> UInt8 {
        colours[row / Self.patchRows * Self.patchesAcross + column / 2 / Self.patchPairs]
    }

    // One BGRA pixel per cell, to be enlarged without smoothing. `level` dims the light alone.
    public func pixels(level: Double = 1) -> [UInt32] {
        // sRGB is about a 2.2 power, so this is `level` of the light
        let k = pow(max(0, min(1, level)), 1 / 2.2)
        let shades = Pattern.palette.map { p -> UInt32 in
            let c = p.rgb.map { UInt32((Double($0) * k).rounded()) }
            return 0xFF00_0000 | c[0] << 16 | c[1] << 8 | c[2]
        }
        var out = [UInt32](repeating: 0xFF00_0000, count: Self.columns * Self.rows)
        for r in 0..<Self.rows {
            for p in 0..<Self.pairs {
                let shade = shades[Int(colours[r / Self.patchRows * Self.patchesAcross + p / Self.patchPairs])]
                out[r * Self.columns + 2 * p + (left[r * Self.pairs + p] ? 0 : 1)] = shade
            }
        }
        return out
    }
}
