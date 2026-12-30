import AlethesCore
import Foundation

// Which way up each camera is mounted, by where the upper and the lower half of the pattern fall in its view.
// Turns the cameras, and returns what it could not tell.
@MainActor func standUpright(_ look: Look, _ feeds: [Side: CameraFeed]) -> [Side] {
    var unsure: [Side] = []
    for (side, f) in feeds {
        guard let (up, low) = look.halves[side] else { unsure.append(side); continue }
        let dx = up.x - low.x, dy = up.y - low.y
        guard min(up.sum, low.sum) > 330, max(abs(dx), abs(dy)) > 40, max(abs(dx), abs(dy)) > 1.5 * min(abs(dx), abs(dy)) else { unsure.append(side); continue }
        let need = abs(dy) > abs(dx) ? (dy < 0 ? 0 : 180) : (dx > 0 ? 270 : 90)
        print("\(side) up is (\(Int(dx)), \(Int(dy))) in its picture: turn \(need) more")
        if need != 0 { f.stand((f.turn + need) % 360) }
    }
    fflush(stdout)
    return unsure
}

@MainActor func awaitHealth(_ feeds: [Side: CameraFeed]) async throws {
    for _ in 0..<100 where !feeds.values.allSatisfy(\.healthy) { try await Task.sleep(for: .milliseconds(100)) }
    guard feeds.values.allSatisfy(\.healthy) else { throw ProtoError("a camera sends damaged pictures. Unplug it and plug it in again.") }
}

// The gain at which most of what the projector lights can be read, each camera for itself. Lamps in view do not count.
@MainActor func settleLight(_ projector: Projector, _ feeds: [Side: CameraFeed], exposure: Int, level: Double) async throws {
    final class Box: @unchecked Sendable {
        let lock = NSLock()
        var from = Double.infinity
        var seen: [Side: [UInt8]] = [:]
    }
    let box = Box(), before = feeds.mapValues(\.gainNow)
    let ids = feeds.map { side, f in
        (f, f.add { image, pts in
            guard box.lock.withLock({ pts > box.from && box.seen[side] == nil }) else { return }
            let y = luma(image)
            box.lock.withLock { box.seen[side] = y }
        })
    }
    defer { for (f, id) in ids { f.remove(id) } }
    func seen(_ changed: Bool, wait: Double) async throws -> [Side: [UInt8]] {
        projector.show(pattern(changed, changed, level: level))
        box.lock.withLock { (box.from, box.seen) = (Timeline.now + wait, [:]) }
        let limit = Timeline.now + 3
        while box.lock.withLock({ box.seen.count < feeds.count }) {
            guard Timeline.now < limit else { throw ProtoError("a camera sends no pictures") }
            try await Task.sleep(for: .milliseconds(10))
        }
        return box.lock.withLock { box.seen }
    }
    for f in feeds.values { f.hold(exposure: exposure, gain: 0) }
    // every dot's place, lit in the one and dark in the other
    let dark = try await seen(true, wait: 0.5), lit = try await seen(false, wait: 0.5)
    var spots: [Side: [Int]] = [:], best: [Side: (gain: Int, worth: Double)] = [:]
    for (side, a) in lit {
        guard let b = dark[side], a.count == b.count else { continue }
        spots[side] = stride(from: 0, to: a.count, by: 23).filter { Int(a[$0]) - Int(b[$0]) > 6 && b[$0] < 200 }
    }
    for gain in [0, 5, 10, 15, 20, 30, 40] {
        for f in feeds.values { f.hold(exposure: exposure, gain: gain) }
        let now = try await seen(false, wait: 0.3)
        for (side, y) in now {
            guard let s = spots[side], s.count > 300 else { continue }
            // most of it neither lost in the dark nor burnt out: one pale thing close by may glare
            let v = s.map { y[$0] }.sorted(), worth = Double(v.filter { $0 > 45 && $0 < 225 }.count) / Double(v.count)
            print("\(side) gain \(gain): middle \(v[v.count / 2]) bright \(v[v.count * 98 / 100]), \(Int(100 * worth)) % readable")
            if worth > (best[side]?.worth ?? 0) - 0.01 { best[side] = (gain, max(worth, best[side]?.worth ?? 0)) }
        }
    }
    for (side, f) in feeds { f.hold(exposure: exposure, gain: best[side]?.gain ?? before[side] ?? 0) }
    fflush(stdout)
}
