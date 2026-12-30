import AlethesCore
import CoreVideo
import Foundation

struct DrawnMark {
    var slot: UInt32
    var upper: [UInt8]
    var lower: [UInt8]
}

// Textured, scrolling frames lit in the slot's two colours, with the slot and frame numbers as
// bars, so a decoded frame says which slot was on screen when it was filmed.
final class SyntheticCamera {
    static let bar = 32
    let width: Int
    let height: Int
    private let texture: [UInt8]
    private let span: Int
    private var pool: CVPixelBufferPool!

    init(width: Int, height: Int) {
        self.width = width
        self.height = height
        span = width + 1024
        var t = [UInt8](repeating: 0, count: span * height)
        var x: UInt32 = 0x1234_5678
        for y in 0..<height {
            for c in 0..<span {
                x ^= x << 13
                x ^= x >> 17
                x ^= x << 5
                let wave = 40 * sin(Double(c) / 37) * cos(Double(y) / 53)
                t[y * span + c] = UInt8(120 + wave + Double(x & 15))
            }
        }
        texture = t
        let attributes: [CFString: Any] = [
            kCVPixelBufferPixelFormatTypeKey: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
            kCVPixelBufferWidthKey: width, kCVPixelBufferHeightKey: height,
            kCVPixelBufferIOSurfacePropertiesKey: [:] as [CFString: Any],
        ]
        CVPixelBufferPoolCreate(nil, nil, attributes as CFDictionary, &pool)
    }

    private static func chroma(_ c: [UInt8]) -> UInt16 {
        let (r, g, b) = (Double(c[0]), Double(c[1]), Double(c[2]))
        let y = 0.2126 * r + 0.7152 * g + 0.0722 * b
        let cb = UInt16(128 + (b - y) / 1.8556 * 224 / 255), cr = UInt16(128 + (r - y) / 1.5748 * 224 / 255)
        return cr << 8 | cb
    }

    func frame(_ index: Int, mark: DrawnMark) -> CVPixelBuffer? {
        var out: CVPixelBuffer?
        guard CVPixelBufferPoolCreatePixelBuffer(nil, pool, &out) == kCVReturnSuccess, let p = out else { return nil }
        CVPixelBufferLockBaseAddress(p, [])
        defer { CVPixelBufferUnlockBaseAddress(p, []) }
        let shift = (index * 6) % 1024
        let luma = CVPixelBufferGetBaseAddressOfPlane(p, 0)!
        let row = CVPixelBufferGetBytesPerRowOfPlane(p, 0)
        texture.withUnsafeBytes { t in
            for y in 0..<height { memcpy(luma + y * row, t.baseAddress! + y * span + shift, width) }
        }
        for (line, value) in [mark.slot, UInt32(index)].enumerated() {
            for bit in 0..<24 {
                let v: Int32 = value >> UInt32(23 - bit) & 1 == 1 ? 235 : 16
                for y in line * Self.bar..<(line + 1) * Self.bar { memset(luma + y * row + bit * Self.bar, v, Self.bar) }
            }
        }
        let c = CVPixelBufferGetBaseAddressOfPlane(p, 1)!
        let crow = CVPixelBufferGetBytesPerRowOfPlane(p, 1)
        for (range, colour) in [(0..<height / 4, mark.upper), (height / 4..<height / 2, mark.lower)] {
            var pair = Self.chroma(colour)
            for y in range { memset_pattern2(c + y * crow, &pair, width) }
        }
        return p
    }
}

private func memset_pattern2(_ p: UnsafeMutableRawPointer, _ pair: inout UInt16, _ count: Int) {
    var four = UInt32(pair) << 16 | UInt32(pair)
    memset_pattern4(p, &four, count)
}

// Calls `body` with each due time on its own thread, on an absolute schedule.
final class Metronome: @unchecked Sendable {
    private let lock = NSLock()
    private var on = true
    private let done = DispatchSemaphore(value: 0)
    private(set) var late = 0

    init(_ name: String, period: Double, start: Double, body: @escaping (Int, Double) -> Void) {
        let t = Thread { [self] in
            var info = mach_timebase_info()
            mach_timebase_info(&info)
            let perSecond = 1e9 * Double(info.denom) / Double(info.numer)
            var k = 0
            while lock.withLock({ on }) {
                let due = start + Double(k) * period
                mach_wait_until(UInt64(due * perSecond))
                let behind = Timeline.now - due
                if behind > period {
                    let skipped = Int(behind / period)
                    late += skipped
                    k += skipped
                }
                body(k, start + Double(k) * period)
                k += 1
            }
            done.signal()
        }
        t.name = name
        t.qualityOfService = .userInteractive
        t.start()
    }

    func stop() {
        lock.withLock { on = false }
        done.wait()
    }
}
