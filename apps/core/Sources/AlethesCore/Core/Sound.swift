import Accelerate
import CryptoKit
import Foundation

// The sound a phone plays for a slot: noise between 15 and 19.5 kHz drawn from the slot's seed, the same on every
// machine (docs/PROTOCOL.md, "Sound and place").
public enum IssuedSound {
    public static let rate = 48000.0
    public static let count = 9600
    public static let seconds = 0.2
    private static let first = 3001, tones = 899, fade = 240

    public static func samples(seed: [UInt8]) -> [Float] {
        var raw = [UInt8]()
        raw.reserveCapacity(57 * 32)
        for i in UInt32(0)..<57 {
            var h = SHA256()
            h.update(data: Array("boreal/2/sound".utf8))
            h.update(data: seed)
            h.update(data: withUnsafeBytes(of: i.bigEndian) { Array($0) })
            raw += Array(h.finalize())
        }
        typealias V = SIMD8<Double>
        var x = [Double](repeating: 0, count: count)
        // eight tones at a time, each a phasor turned once a sample
        for block in stride(from: 0, to: tones, by: 8) {
            var re = V.zero, im = V.zero, cr = V.zero, ci = V.zero
            for k in 0..<min(8, tones - block) {
                let j = block + k, p = 2 * Double.pi * Double(UInt16(raw[2 * j]) << 8 | UInt16(raw[2 * j + 1])) / 65536, w = 2 * Double.pi * Double(first + j) / Double(count)
                re[k] = cos(p)
                im[k] = sin(p)
                cr[k] = cos(w)
                ci[k] = sin(w)
            }
            x.withUnsafeMutableBufferPointer { b in
                for t in 0..<count {
                    b[t] += re.sum()
                    let r = re * cr - im * ci
                    im = re * ci + im * cr
                    re = r
                }
            }
        }
        for t in 0..<fade {
            x[t] *= 0.5 - 0.5 * cos(.pi * Double(t) / Double(fade))
            x[count - 1 - t] *= 0.5 - 0.5 * cos(.pi * Double(t + 1) / Double(fade))
        }
        let top = x.reduce(0) { max($0, abs($1)) }
        return x.map { Float($0 / top) }
    }
}

// A symmetric filter over a stream that keeps one sample in `down`. Sample n of what comes out belongs to sample
// n * down of what goes in: the filter's delay is only a wait.
public struct StreamFilter {
    private let taps: [Float], down: Int
    private var held: [Float]

    public init(taps: [Float], down: Int = 1) {
        precondition(taps.count % 2 == 1)
        (self.taps, self.down) = (taps, down)
        held = [Float](repeating: 0, count: taps.count / 2)
    }

    public mutating func push(_ x: [Float]) -> [Float] {
        held += x
        let n = held.count >= taps.count ? (held.count - taps.count) / down + 1 : 0
        guard n > 0 else { return [] }
        var out = [Float](repeating: 0, count: n)
        vDSP_desamp(held, vDSP_Stride(down), taps, &out, vDSP_Length(n), vDSP_Length(taps.count))
        held.removeFirst(n * down)
        return out
    }

    public mutating func finish() -> [Float] { push([Float](repeating: 0, count: taps.count / 2)) }

    // The sum of band passes, windowed so that what lies outside them falls below a thousandth.
    public static func bands(_ bands: [ClosedRange<Double>], rate: Double, taps n: Int) -> [Float] {
        let mid = n / 2
        func low(_ f: Double, _ k: Int) -> Double { k == 0 ? 2 * f / rate : sin(2 * .pi * f / rate * Double(k)) / (.pi * Double(k)) }
        return (0..<n).map { i in
            let k = i - mid, u = 2 * Double.pi * Double(i) / Double(n - 1), window = 0.42 - 0.5 * cos(u) + 0.08 * cos(2 * u)
            return Float(window * bands.reduce(0) { $0 + low($1.upperBound, k) - ($1.lowerBound > 0 ? low($1.lowerBound, k) : 0) })
        }
    }
}

// The two parts of a room's sound that are kept: the mains' hum, and the band the issued sounds lie in. Everything
// people say falls outside both.
public struct RoomSound {
    public static let humRate = 3000.0
    // the hum of a quiet room is under the last bit of 16
    public static let humGain: Float = 32
    // an echo is thirty decibels and more under the sound itself, which the microphone hears at a few steps of 16 bits
    public static let echoGain: Float = 64
    static let part = 9600

    private var near: StreamFilter, comb: StreamFilter, high: StreamFilter
    private var hum = [Float](), echo = [Float](), humDone = 0, echoDone = 0
    private let start: Double

    // `start` is the time of the first sample, in ms on the recorder's clock. Sound comes in at 48 kHz.
    public init(start: Double, mains: Double) {
        self.start = start
        near = StreamFilter(taps: StreamFilter.bands([0...1400], rate: IssuedSound.rate, taps: 321), down: 16)
        let tones = stride(from: mains, through: 1000, by: mains).map { ($0 - 4)...($0 + 4) }
        comb = StreamFilter(taps: StreamFilter.bands(tones, rate: Self.humRate, taps: 2401))
        high = StreamFilter(taps: StreamFilter.bands([15000...19500], rate: IssuedSound.rate, taps: 513))
    }

    // Blocks that are full now.
    public mutating func push(_ x: [Float]) -> [Data] {
        echo += high.push(x)
        hum += comb.push(near.push(x))
        return blocks(all: false)
    }

    public mutating func finish() -> [Data] {
        echo += high.finish()
        hum += comb.push(near.finish()) + comb.finish()
        return blocks(all: true)
    }

    private mutating func blocks(all: Bool) -> [Data] {
        var out = [Data]()
        func cut(_ x: inout [Float], _ done: inout Int, _ size: Int, _ id: UInt8, _ rate: Double, _ gain: Float) {
            while x.count >= size || (all && !x.isEmpty) {
                let n = min(size, x.count)
                out.append(InfoBlock.sound(part: id, rate: UInt32(rate), timeMs: start + Double(done) * 1000 / rate, samples: x[0..<n].map { Int16(max(-32767, min(32767, ($0 * gain * 32767).rounded()))) }))
                x.removeFirst(n)
                done += n
            }
        }
        cut(&hum, &humDone, Self.part / 16, 0, Self.humRate, Self.humGain)
        cut(&echo, &echoDone, Self.part, 1, IssuedSound.rate, Self.echoGain)
        return out
    }
}

public enum InfoBlock {
    public static func sound(part: UInt8, rate: UInt32, timeMs: Double, samples: [Int16]) -> Data {
        var d = Data("SND1".utf8) + [part, 0, 0, 0]
        withUnsafeBytes(of: rate.littleEndian) { d.append(contentsOf: $0) }
        withUnsafeBytes(of: timeMs.bitPattern.littleEndian) { d.append(contentsOf: $0) }
        samples.map(\.littleEndian).withUnsafeBytes { d.append(contentsOf: $0) }
        return d
    }

    public static func played(slot: UInt64, timeMs: Double) -> Data { json("SNP1", ["slot": slot, "time_ms": timeMs]) }

    // Everything that is not known is left out. The salt keeps anyone from guessing the place from the block's hash.
    public static func place(timeMs: Double, at: (Double, Double)?, errorM: Double?, heightM: Double?, heightErrorM: Double?, simulated: Bool?, hPa: Double?) -> Data {
        var o: [String: Any] = ["time_ms": timeMs, "salt": (0..<16).map { _ in String(format: "%02x", UInt8.random(in: 0...255)) }.joined()]
        if let at { o["at"] = [at.0, at.1] }
        for (k, v) in [("error_m", errorM), ("height_m", heightM), ("height_error_m", heightErrorM), ("hpa", hPa)] { if let v { o[k] = v } }
        if let simulated { o["simulated"] = simulated }
        return json("PLC1", o)
    }

    private static func json(_ magic: String, _ o: [String: Any]) -> Data {
        Data(magic.utf8) + ((try? JSONSerialization.data(withJSONObject: o, options: .sortedKeys)) ?? Data("{}".utf8))
    }
}
