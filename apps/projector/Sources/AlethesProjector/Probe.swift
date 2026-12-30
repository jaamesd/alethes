import AVFoundation
import AlethesCore
import CoreImage
import Foundation

// What this very rig does: whether the cameras hold still when the light changes, what an exposure is worth,
// how late the light comes, and a picture of each view. Run as: open "Alethes Projector.app" --args --probe FOLDER
@MainActor func probe(_ projector: Projector, _ feeds: [Side: CameraFeed], to folder: URL) async throws {
    guard feeds.count == 2 else { throw ProtoError("\(feeds.count) cameras of the rig are here, not 2") }
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    final class Box: @unchecked Sendable {
        let lock = NSLock()
        var light: [Side: [[Double]]] = [:]
        var wanted: [Side: String] = [:]
        let context = CIContext()
    }
    let box = Box()
    let ids = feeds.map { side, f in
        (f, f.add { image, pts in
            let y = luma(image)
            var sum = 0, n = 0
            for i in stride(from: 0, to: y.count, by: 31) { (sum, n) = (sum + Int(y[i]), n + 1) }
            let name = box.lock.withLock { () -> String? in
                box.light[side, default: []].append([pts, Double(sum) / Double(max(n, 1)), Timeline.now])
                return box.wanted.removeValue(forKey: side)
            }
            if let name { try? box.context.writePNGRepresentation(of: CIImage(cvPixelBuffer: image), to: folder.appendingPathComponent("\(side.rawValue)_\(name).png"), format: .RGBA8, colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!) }
        })
    }
    defer { for (f, id) in ids { f.remove(id) } }
    print("could not tell:", standUpright(try await look(projector, feeds, level: 0.6), feeds))
    try await settleLight(projector, feeds, exposure: 160, level: 0.6)
    var steps: [[String: Any]] = []
    func step(_ name: String, _ p: Projector.Picture, _ seconds: Double, picture: Bool = false) async throws {
        steps.append(["name": name, "at": Timeline.now])
        projector.show(p)
        try await Task.sleep(for: .seconds(seconds * 0.7))
        if picture { box.lock.withLock { for s in feeds.keys { box.wanted[s] = name } } }
        try await Task.sleep(for: .seconds(seconds * 0.3))
    }
    let seed = Hash32(hex: String(repeating: "5a", count: 32))!
    let still = Projector.Picture(width: Field.columns, height: Field.rows, pixels: Field(seed: seed, colourSeed: seed).pixels(level: 0.6))
    try await step("black", .plain(0), 2, picture: true)
    try await step("white", .plain(255), 3, picture: true)
    try await step("black again", .plain(0), 3)
    try await step("field", still, 2, picture: true)
    for i in 0..<8 { try await step("lag \(i)", .plain(i % 2 == 0 ? 0 : 255), 0.7) }
    let light = box.lock.withLock { box.light }
    let out: [String: Any] = ["steps": steps, "light": Dictionary(uniqueKeysWithValues: light.map { ($0.key.rawValue, $0.value) }),
                              "cameras": Dictionary(uniqueKeysWithValues: feeds.map { ($0.key.rawValue, Measure.describe($0.value)) }), "dropped": Dictionary(uniqueKeysWithValues: feeds.map { ($0.key.rawValue, $0.value.dropped) })]
    try JSONSerialization.data(withJSONObject: out).write(to: folder.appendingPathComponent("probe.json"))
    print("probe done")
    fflush(stdout)
}

// How many frames really come, by format and by whether the exposure is held. Both cameras run together, as they will.
@MainActor func rates(heights: [Int]) async throws {
    final class Times: @unchecked Sendable { let lock = NSLock(); var at: [Double] = [] }
    for height in heights {
        for kind in ["yuvs", "420v", "2vuy"] {
            var feeds: [CameraFeed] = [], times: [Times] = []
            for d in CameraFeed.all() {
                let f = try CameraFeed(d, height: height, fps: 60, kind: kind), t = Times()
                f.add { _, pts in t.lock.withLock { t.at.append(pts) } }
                f.start()
                feeds.append(f)
                times.append(t)
            }
            try await Task.sleep(for: .seconds(1.2))
            for held in [false, true] {
                if held { for f in feeds { f.hold(exposure: 80, gain: 0) } }
                try await Task.sleep(for: .seconds(0.4))
                for t in times { t.lock.withLock { t.at = [] } }
                try await Task.sleep(for: .seconds(1.2))
                let r = times.map { t in t.lock.withLock { t.at.count > 1 ? Double(t.at.count - 1) / (t.at.last! - t.at.first!) : 0 } }
                print("\(feeds[0].width)x\(feeds[0].height) \(kind) \(held ? "held" : "auto") \(r.map { String(format: "%.1f", $0) }) dropped \(feeds.map(\.dropped))")
                fflush(stdout)
            }
            for f in feeds { f.auto(); f.stop() }
            try await Task.sleep(for: .seconds(0.5))
        }
    }
    print("rates done")
    fflush(stdout)
}

// Frames and light of both cameras, three times a second, while something else turns their settings.
@MainActor func meter(seconds: Double) async throws {
    final class Seen: @unchecked Sendable { let lock = NSLock(); var n = 0, light = 0.0 }
    var feeds: [CameraFeed] = [], seen: [Seen] = []
    for d in CameraFeed.all() {
        let f = try CameraFeed(d, height: 1080, fps: 60), s = Seen()
        f.add { image, _ in
            let y = luma(image)
            var sum = 0
            for i in stride(from: 0, to: y.count, by: 997) { sum += Int(y[i]) }
            s.lock.withLock { (s.n, s.light) = (s.n + 1, Double(sum) / Double(y.count / 997)) }
        }
        f.start()
        feeds.append(f)
        seen.append(s)
    }
    let end = Timeline.now + seconds
    var last = Timeline.now
    while Timeline.now < end {
        try await Task.sleep(for: .milliseconds(333))
        let now = Timeline.now
        print(String(format: "%.2f", Date().timeIntervalSince1970), seen.map { s in s.lock.withLock { () -> String in
            defer { s.n = 0 }
            return String(format: "%5.1f fps light %5.1f", Double(s.n) / (now - last), s.light)
        } }.joined(separator: " | "))
        fflush(stdout)
        last = now
    }
    for f in feeds { f.auto(); f.stop() }
    print("meter done")
    fflush(stdout)
}

// Whether starts come out clean, by what the cameras are told before: frames a second of each.
@MainActor func starts() async throws {
    final class Times: @unchecked Sendable { let lock = NSLock(); var n = 0 }
    for (n, told) in ["auto", "nothing", "held", "nothing", "auto", "nothing", "held", "nothing", "auto", "nothing", "held", "nothing"].enumerated() {
        var feeds: [CameraFeed] = [], times: [Times] = []
        for d in CameraFeed.all() {
            let f = try CameraFeed(d, height: 1080, fps: 60), t = Times()
            f.add { _, _ in t.lock.withLock { t.n += 1 } }
            if told == "auto" { f.auto() } else if told == "held" { f.hold(exposure: 80, gain: 0) }
            f.start()
            feeds.append(f)
            times.append(t)
        }
        try await Task.sleep(for: .seconds(1))
        for t in times { t.lock.withLock { t.n = 0 } }
        let from = Timeline.now
        try await Task.sleep(for: .seconds(0.8))
        let took = Timeline.now - from
        print("\(n) told \(told): \(times.map { t in t.lock.withLock { String(format: "%5.1f", Double(t.n) / took) } }.joined(separator: " "))")
        fflush(stdout)
        for f in feeds { f.stop() }
        try await Task.sleep(for: .seconds(0.4))
    }
    print("starts done")
    fflush(stdout)
}
