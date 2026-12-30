import AlethesCore
import CoreVideo
import Foundation

// The whole recorder without the hardware: maps from examiner/projector/sim_maps.py say, for every pixel of either camera, which spot of
// the projector's picture lights it and how strongly. Times, slots, encoders and notaries are the real ones.
final class SimulatedRig: @unchecked Sendable {
    private struct Info: Decodable {
        let width: Int, height: Int, frames: Int
        let period, exposure, lag, readout: Double
    }
    private let info: Info
    private let maps: [Side: Data]
    private let lock = NSLock()
    private var shown: [(at: Double, light: [SIMD3<Float>])] = []
    private let palette: [SIMD3<Float>]
    private let gamma: [UInt8]
    let level: Float
    private static let noise = (0..<65536).map { _ in (Float.random(in: -1...1) + Float.random(in: -1...1) + Float.random(in: -1...1)) }

    init(_ folder: URL, level: Double) throws {
        info = try JSONDecoder().decode(Info.self, from: Data(contentsOf: folder.appendingPathComponent("maps.json")))
        maps = try Dictionary(uniqueKeysWithValues: Side.allCases.map { ($0, try Data(contentsOf: folder.appendingPathComponent("\($0.rawValue).bin"), options: .alwaysMapped)) })
        palette = Pattern.palette.map { p in
            let c = p.rgb.map { v -> Float in let x = Float(v) / 255; return x <= 0.04045 ? x / 12.92 : powf((x + 0.055) / 1.055, 2.4) }
            return SIMD3(c[0], c[1], c[2])
        }
        gamma = (0...4096).map { i in
            let x = Float(i) / 4096
            return UInt8(((x < 0.0031308 ? 12.92 * x : 1.055 * powf(x, 1 / 2.4) - 0.055) * 255).rounded())
        }
        self.level = Float(level)
    }

    var size: (Int, Int) { (info.width, info.height) }

    func show(_ d: Drawing, at t: Double) {
        let f = d.field()
        var light = [SIMD3<Float>](repeating: .zero, count: Field.columns * Field.rows)
        for r in 0..<Field.rows { for c in 0..<Field.columns where f.lit(c, r) { light[r * Field.columns + c] = palette[Int(f.colour(c, r))] * level } }
        lock.withLock {
            shown.append((t, light))
            if shown.count > 24 { shown.removeFirst() }
        }
    }

    // What `side` films in an exposure that begins at `pts`: line by line, as a rolling shutter does
    func frame(_ side: Side, at pts: Double, from start: Double) -> CVPixelBuffer? {
        let (w, h) = size, shown = lock.withLock { self.shown }, map = maps[side]!
        var out: CVPixelBuffer?
        CVPixelBufferCreate(nil, w, h, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, [kCVPixelBufferIOSurfacePropertiesKey: [:] as [CFString: Any]] as CFDictionary, &out)
        guard let p = out else { return nil }
        let k = Int((pts - start) / info.period) % (2 * info.frames - 2), n = k < info.frames ? k : 2 * info.frames - 2 - k
        CVPixelBufferLockBaseAddress(p, [])
        defer { CVPixelBufferUnlockBaseAddress(p, []) }
        let ys = CVPixelBufferGetBaseAddressOfPlane(p, 0)!.assumingMemoryBound(to: UInt8.self), yr = CVPixelBufferGetBytesPerRowOfPlane(p, 0)
        let cs = CVPixelBufferGetBaseAddressOfPlane(p, 1)!.assumingMemoryBound(to: UInt8.self), cr = CVPixelBufferGetBytesPerRowOfPlane(p, 1)
        nonisolated(unsafe) let (ys_, cs_) = (ys, cs)
        let shift = Int.random(in: 0..<Self.noise.count)
        map.withUnsafeBytes { raw in
            nonisolated(unsafe) let m = raw.baseAddress!.assumingMemoryBound(to: Float16.self) + n * w * h * 8
            Self.noise.withUnsafeBufferPointer { noise_ in gamma.withUnsafeBufferPointer { gamma_ in
                nonisolated(unsafe) let (noise, gamma) = (noise_, gamma_)
                let bands = 24
                DispatchQueue.concurrentPerform(iterations: bands) { band in
                    var light = [SIMD3<Float>](repeating: .zero, count: Field.columns * Field.rows)
                    var mixed: [(Float, Int)] = []
                    for y in (h / 2 * band / bands * 2)..<(h / 2 * (band + 1) / bands * 2) {
                        let a = pts + Double(y) / Double(h) * info.readout - info.lag, b = a + info.exposure
                        // shares of the exposure that each picture had, in steps of a fiftieth
                        var mix: [(Float, Int)] = []
                        for i in shown.indices {
                            let from = max(a, shown[i].at), to = min(b, i + 1 < shown.count ? shown[i + 1].at : .infinity)
                            if to > from { mix.append((Float(((to - from) / info.exposure * 50).rounded() / 50), i)) }
                        }
                        if !mix.elementsEqual(mixed, by: ==) {
                            mixed = mix
                            for q in light.indices { light[q] = mix.reduce(.zero) { $0 + shown[$1.1].light[q] * $1.0 } }
                        }
                        light.withUnsafeBufferPointer { light in
                            var r = (shift &+ y &* 7919) & 0xFFFF
                            for x in 0..<w {
                                let q = m + (y * w + x) * 8
                                var c = SIMD3(Float(q[5]), Float(q[6]), Float(q[7]))
                                let u = Float(q[0]), v = Float(q[1])
                                if u >= 0, v >= 0, u < Float(Field.width), v < Float(Field.height) {
                                    c += light[Int(v) / Field.cell * Field.columns + Int(u) / Field.cell] * SIMD3(Float(q[2]), Float(q[3]), Float(q[4]))
                                }
                                r = (r &+ 1) & 0xFFFF
                                c += noise[r] * (max(c.y, 0) * 3e-4 + 8e-6).squareRoot()
                                let g = SIMD3<Int32>(c.clamped(lowerBound: .zero, upperBound: .one) * 4096)
                                let (rd, gr, bl) = (Float(gamma[Int(g.x)]), Float(gamma[Int(g.y)]), Float(gamma[Int(g.z)]))
                                let l = 0.2126 * rd + 0.7152 * gr + 0.0722 * bl
                                ys_[y * yr + x] = UInt8(16 + l * 219 / 255)
                                if y & 1 == 0, x & 1 == 0 {
                                    cs_[y / 2 * cr + x] = UInt8(max(16, min(240, 128 + (bl - l) / 1.8556 * 224 / 255)))
                                    cs_[y / 2 * cr + x + 1] = UInt8(max(16, min(240, 128 + (rd - l) / 1.5748 * 224 / 255)))
                                }
                            }
                        }
                    }
                }
            } }
        }
        return p
    }
}

// A clock on its own thread.
final class Beat: @unchecked Sendable {
    private var on = true
    private let done = DispatchSemaphore(value: 0)
    init(every period: Double, from start: Double, _ body: @escaping @Sendable (Double) -> Void) {
        let t = Thread { [self] in
            var due = start
            while on {
                let wait = due - Timeline.now
                if wait > 0.0002 { Thread.sleep(forTimeInterval: wait) }
                body(due)
                due += period
                if Timeline.now > due + period { due += period * ((Timeline.now - due) / period).rounded(.down) }
            }
            done.signal()
        }
        t.qualityOfService = .userInteractive
        t.start()
    }
    func stop() {
        on = false
        done.wait()
    }
}

func simulate(_ maps: URL, to out: URL, seconds: Double, fps: Double, slotMs: UInt32, notaries: [String], calibration: Any?) async throws {
    let rig = try SimulatedRig(maps, level: 1)
    let rec = try await RigRecorder(notaries: notaries, directory: out, sizes: [.left: rig.size, .right: rig.size], fps: fps, slotMs: slotMs, level: 1, device: "simulated rig")
    let start = Timeline.now + 0.05
    let screen = Beat(every: 1 / 60, from: start) { t in if let d = rec.session.slotDue(at: t + 1 / 60) { rig.show(d, at: t + 1 / 60) ; rec.began(t + 1 / 60) } }
    // the two cameras are not in step, as two USB cameras are not
    let cams = [(Side.left, 0.004, 1.0), (.right, 0.011, 1.0003)].map { side, off, slow in
        Beat(every: slow / fps, from: start + off) { _ in
            let pts = Timeline.now
            if let f = rig.frame(side, at: pts, from: start) { rec.frame(f, pts, side) }
        }
    }
    try await Task.sleep(for: .seconds(seconds))
    cams.forEach { $0.stop() }
    screen.stop()
    var capture: [String: Any] = ["simulated": true, "slot_ms": Int(slotMs), "fps": fps]
    if let calibration { capture["calibration"] = calibration }
    let s = try await rec.close(capture: capture)
    let waits = s.traces.compactMap { t in t.receipted.compactMap { $0 }.max().map { ($0 - t.pts) * 1000 } }.sorted()
    print("session \(s.session.hex)")
    print("frames \(s.traces.count) slots \(s.slots) missed \(s.missedSlots) late \(s.lateSlots) unanchored \(s.unanchoredSlots); taken to signed ms median \(waits.isEmpty ? 0 : Int(waits[waits.count / 2])) worst \(Int(waits.last ?? 0)) \(s.notes)")
}
