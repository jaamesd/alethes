import AlethesCore
import CoreVideo
import Foundation

// Pictures from which examiner/projector/calibrate.py works out where the cameras and the projector stand: Gray codes across and
// down, each with its opposite, while nothing moves. They are kept as raw luma, one file per camera and picture.
enum Measure {
    static let width = 1920, height = 1080

    static func pictures() -> [(name: String, picture: Projector.Picture)] {
        func bars(_ across: Bool, _ bit: Int, _ inverse: Bool) -> Projector.Picture {
            let n = across ? width : height
            let line = (0..<n).map { i -> UInt32 in ((i ^ i >> 1) >> bit & 1 == 1) != inverse ? 0xFFFF_FFFF : 0xFF00_0000 }
            return across ? .init(width: n, height: 1, pixels: line) : .init(width: 1, height: n, pixels: line)
        }
        var out: [(String, Projector.Picture)] = [("white", .plain(255)), ("black", .plain(0))]
        for bit in (0..<11).reversed() {
            for (axis, across) in [("x", true), ("y", false)] {
                for inverse in [false, true] { out.append(("\(axis)\(bit)\(inverse ? "n" : "p")", bars(across, bit, inverse))) }
            }
        }
        return out
    }

    // `settle`: longer than any projector lags. Then a few frames are averaged.
    static func run(_ projector: Projector, _ feeds: [Side: CameraFeed], to folder: URL, settle: Double = 0.3, frames: Int = 3, note: @escaping (Double) -> Void) async throws {
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        final class Box: @unchecked Sendable {
            let lock = NSLock()
            var from = Double.infinity
            var sums: [Side: [UInt16]] = [:]
            var counts: [Side: Int] = [:]
        }
        let box = Box()
        let ids = feeds.map { side, feed in
            (feed, feed.add { image, pts in
                guard box.lock.withLock({ pts >= box.from && box.counts[side, default: 0] < frames }) else { return }
                let y = luma(image)
                box.lock.withLock {
                    guard pts >= box.from else { return }
                    var s = box.sums[side] ?? [UInt16](repeating: 0, count: y.count)
                    for i in 0..<min(s.count, y.count) { s[i] &+= UInt16(y[i]) }
                    box.sums[side] = s
                    box.counts[side, default: 0] += 1
                }
            })
        }
        defer { for (feed, id) in ids { feed.remove(id) } }
        let all = pictures()
        for (n, p) in all.enumerated() {
            projector.show(p.picture)
            box.lock.withLock { (box.from, box.sums, box.counts) = (Timeline.now + settle, [:], [:]) }
            let limit = Timeline.now + settle + 3
            while !box.lock.withLock({ feeds.keys.allSatisfy { box.counts[$0, default: 0] >= frames } }) {
                guard Timeline.now < limit else { throw ProtoError("a camera stopped sending pictures") }
                try await Task.sleep(for: .milliseconds(5))
            }
            let sums = box.lock.withLock { box.sums }
            for (side, s) in sums {
                let mean = s.map { UInt8(min(255, Int($0) / frames)) }
                try Data(mean).write(to: folder.appendingPathComponent("\(side.rawValue)_\(p.name).luma"))
            }
            note(Double(n + 1) / Double(all.count))
        }
        projector.show(.plain(0))
        var info: [String: Any] = ["projector": ["size": [width, height], "name": await projector.screen.localizedName]]
        for (side, f) in feeds { info[side.rawValue] = describe(f) }
        try JSONSerialization.data(withJSONObject: info, options: [.prettyPrinted, .sortedKeys]).write(to: folder.appendingPathComponent("measure.json"))
    }

    static func describe(_ f: CameraFeed) -> [String: Any] {
        ["name": f.device.localizedName, "id": f.device.uniqueID, "size": [f.width, f.height], "fps": f.fps, "settings": f.settings, "turn": f.turn, "restarts": f.restarts]
    }
}
