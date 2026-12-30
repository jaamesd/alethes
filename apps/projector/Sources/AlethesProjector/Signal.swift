import Accelerate
import AlethesCore
import CoreGraphics
import Foundation
import os

// A projector takes up to two refreshes longer to show a picture after it has just woken, and keeps doing so. Starting its signal again
// gets it out of that, sometimes only at the third or eighth try; once quick, it stays quick until it sleeps.

// What the cameras see of the coded pattern while it changes: how late, and where its two halves are.
struct Look {
    // from asking for a picture to the middle of its change in the cameras' frames, in seconds; nil when no camera sees the pattern
    var late: Double?
    // where each half of the projector's picture falls in a camera's, and how much of it was seen
    var halves: [Side: (top: Spot, low: Spot)] = [:]
    struct Spot { var x = 0.0, y = 0.0, sum = 0.0 }
}

// The pattern of a recording, standing still. Either half can have its dots changed for their neighbours and other colours:
// the picture gets no brighter or darker by it, so nobody sees a flash.
func pattern(_ top: Bool, _ low: Bool, level: Double) -> Projector.Picture {
    let seed = Hash32(hex: String(repeating: "5a", count: 32))!, other = Hash32(hex: String(repeating: "a7", count: 32))!, w = Field.columns
    var p = Field(seed: seed, colourSeed: seed).pixels(level: level)
    let q = Field(seed: seed, colourSeed: other).pixels(level: level)
    for i in p.indices where i / w < 75 ? top : low { p[i] = q[i ^ 1] }
    return .init(width: w, height: Field.rows, pixels: p)
}

// The same light without dots, for before a recording: an examiner would take dots for the first pattern's, and wrong.
func smooth(level: Double) -> Projector.Picture {
    var p = pattern(false, false, level: level).pixels
    for i in stride(from: 0, to: p.count, by: 2) {
        let c = max(p[i], p[i + 1])
        // half the light of one cell in each of two
        let half = [16, 8, 0].reduce(UInt32(0xFF00_0000)) { $0 | UInt32((Double(c >> UInt32($1) & 0xFF) * pow(0.5, 1 / 2.2)).rounded()) << UInt32($1) }
        (p[i], p[i + 1]) = (half, half)
    }
    return .init(width: Field.columns, height: Field.rows, pixels: p)
}

// Changes one half, then the other, four times each. Leaves the pattern on.
@MainActor func look(_ projector: Projector, _ feeds: [Side: CameraFeed], level: Double) async throws -> Look {
    let every = 97
    let seen = OSAllocatedUnfairLock(initialState: [Side: [(Double, [Float])]]())
    let ids = feeds.map { side, f in
        (f, f.add { image, pts in
            let y = luma(image), v = stride(from: 0, to: y.count, by: every).map { Float(y[$0]) }
            seen.withLock { $0[side, default: []].append((pts, v)) }
        })
    }
    defer { for (f, id) in ids { f.remove(id) } }
    var on = (false, false), steps: [Double] = []
    projector.show(pattern(false, false, level: level))
    try await Task.sleep(for: .milliseconds(450))
    for i in 0..<8 {
        if i % 2 == 0 { on.0.toggle() } else { on.1.toggle() }
        let next = pattern(on.0, on.1, level: level), when = OSAllocatedUnfairLock(initialState: 0.0)
        projector.drive { at in
            when.withLock { w -> Projector.Picture? in
                guard w == 0 else { return nil }
                w = at
                return next
            }
        }
        // never in step with the cameras
        try await Task.sleep(for: .milliseconds(Int.random(in: 250...280)))
        steps.append(when.withLock { $0 })
    }
    projector.show(pattern(on.0, on.1, level: level))
    try await Task.sleep(for: .milliseconds(80))
    return read(seen.withLock { $0 }, steps, widths: feeds.mapValues(\.width), every: every)
}

func read(_ seen: [Side: [(Double, [Float])]], _ steps: [Double], widths: [Side: Int], every: Int) -> Look {
    func dot(_ a: [Float], _ b: [Float]) -> Double { Double(vDSP.dot(a, b)) }
    var out = Look(), times: [[Double]] = [[], []]
    guard steps.count == 8, steps.allSatisfy({ $0 > 0 }) else { return out }
    for (side, frames) in seen {
        // what each state looks like once it has arrived and before the next one can have
        let still = (0...8).compactMap { i -> [Float]? in
            let from = i == 0 ? steps[0] - 0.1 : steps[i - 1] + 0.19, to = i == 8 ? steps[7] + 0.36 : steps[i] + 0.06
            let f = frames.filter { $0.0 > from && $0.0 < to }.map(\.1)
            guard f.count > 1, let n = f.first?.count, f.allSatisfy({ $0.count == n }) else { return nil }
            return vDSP.divide(f.dropFirst().reduce(f[0]) { vDSP.add($0, $1) }, Float(f.count))
        }
        guard still.count == 9 else { continue }
        let change = (0..<8).map { vDSP.subtract(still[$0 + 1], still[$0]) }
        var where_: [[Float]] = []
        for half in 0..<2 {
            // there and back are opposites, which neither noise nor somebody walking by is
            let c = [half, half + 2, half + 4, half + 6].map { change[$0] }
            let same = zip(c, c.dropFirst()).map { a, b in -dot(a, b) / max((dot(a, a) * dot(b, b)).squareRoot(), 1) }.sorted()[1]
            guard same > 0.15 else { break }
            where_.append(vDSP.divide(vDSP.subtract(vDSP.add(c[0], c[2]), vDSP.add(c[1], c[3])), 4))
            for i in stride(from: half, to: 8, by: 2) {
                let d = change[i], all = dot(d, d)
                let after = frames.filter { $0.0 > steps[i] && $0.0 < steps[i] + 0.24 && $0.1.count == d.count }.map { ($0.0, dot(vDSP.subtract($0.1, still[i]), d) / all) }
                guard let k = after.firstIndex(where: { $0.1 > 0.5 }), k > 0 else { continue }
                let (a, b) = (after[k - 1], after[k])
                times[half].append(a.0 + (b.0 - a.0) * (0.5 - a.1) / max(b.1 - a.1, 0.01) - steps[i])
            }
        }
        guard where_.count == 2, let w = widths[side] else { continue }
        var spots = (top: Look.Spot(), low: Look.Spot())
        for (n, d) in vDSP.subtract(vDSP.absolute(where_[0]), vDSP.absolute(where_[1])).enumerated() where abs(d) > 4 {
            let x = Double(n * every % w), y = Double(n * every / w), k = Double(abs(d))
            if d > 0 { spots.top = .init(x: spots.top.x + k * x, y: spots.top.y + k * y, sum: spots.top.sum + k) }
            else { spots.low = .init(x: spots.low.x + k * x, y: spots.low.y + k * y, sum: spots.low.sum + k) }
        }
        func middle(_ s: Look.Spot) -> Look.Spot { .init(x: s.x / max(s.sum, 1), y: s.y / max(s.sum, 1), sum: s.sum) }
        out.halves[side] = (middle(spots.top), middle(spots.low))
    }
    // cameras read from the top down, so the halves arrive a little apart
    if times.allSatisfy({ $0.count >= 2 }) { out.late = times.map { t in t.sorted()[t.count / 2] }.reduce(0, +) / 2 }
    return out
}

// Another rate and back: the projector finds its picture anew. True when the display took both.
@MainActor func restartSignal(_ display: CGDirectDisplayID) async -> Bool {
    guard let now = CGDisplayCopyDisplayMode(display),
          let all = CGDisplayCopyAllDisplayModes(display, nil) as? [CGDisplayMode],
          let other = all.filter({ $0.pixelWidth == now.pixelWidth && $0.pixelHeight == now.pixelHeight && $0.width == now.width && abs($0.refreshRate - now.refreshRate) > 5 }).min(by: { $0.refreshRate < $1.refreshRate }) else { return false }
    guard take(display, other) else { return false }
    try? await Task.sleep(for: .seconds(1.5))
    // a display that comes back may offer its modes anew
    try? await Task.sleep(for: .milliseconds(take(display, now) ? 3000 : 1000))
    return await fullRate(display)
}

private func take(_ display: CGDirectDisplayID, _ m: CGDisplayMode) -> Bool {
    var c: CGDisplayConfigRef?
    guard CGBeginDisplayConfiguration(&c) == .success, CGConfigureDisplayWithDisplayMode(c, display, m, nil) == .success else { return false }
    // for as long as this app runs, whatever happens to it
    return CGCompleteDisplayConfiguration(c, .forAppOnly) == .success
}

// 1920 by 1080 at 60: macOS once came back from a restart with 2048 by 1080 at 24, and the patterns came at that pace.
@discardableResult
@MainActor func fullRate(_ display: CGDirectDisplayID) async -> Bool {
    func right(_ m: CGDisplayMode) -> Bool { m.width == 1920 && m.pixelWidth == 1920 && m.pixelHeight == 1080 && abs(m.refreshRate - 60) < 0.5 }
    for _ in 0..<3 {
        if let now = CGDisplayCopyDisplayMode(display), right(now) { return true }
        guard let m = (CGDisplayCopyAllDisplayModes(display, nil) as? [CGDisplayMode])?.first(where: right) else { return false }
        _ = take(display, m)
        try? await Task.sleep(for: .seconds(3))
    }
    return false
}
