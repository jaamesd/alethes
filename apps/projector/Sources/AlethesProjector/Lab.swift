import AVFoundation
import AlethesCore
import AppKit
import CoreImage
import os

// Where the time between asking for light and filming it goes, by the projector's signal and the camera's format.
// open "Alethes Projector.app" --args --lab FOLDER. Slow flashes only: about one a second.
@MainActor func lab(to folder: URL, only: String?) async throws {
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    final class Seen: @unchecked Sendable {
        let lock = NSLock()
        var light: [[Double]] = []
        var want: URL?
        let context = CIContext()
    }
    final class Shown: @unchecked Sendable { let lock = NSLock(); var at: [[Double]] = [] }
    var runs: [[String: Any]] = []
    func save() throws { try JSONSerialization.data(withJSONObject: runs).write(to: folder.appendingPathComponent("lab.json")) }

    func cameras(_ size: (Int, Int), _ kind: String) throws -> [(CameraFeed, Seen)] {
        try CameraFeed.all().map { d in
            let f = try CameraFeed(d, height: size.1, fps: 60, kind: kind, width: size.0), s = Seen()
            f.add { image, pts in
                let now = Timeline.now, y = luma(image)
                var sum = 0, n = 0
                for i in stride(from: y.count / 4, to: 3 * y.count / 4, by: 61) { (sum, n) = (sum + Int(y[i]), n + 1) }
                let to = s.lock.withLock { () -> URL? in
                    s.light.append([pts, now, Double(sum) / Double(n)])
                    defer { s.want = nil }
                    return s.want
                }
                if let to { try? s.context.writePNGRepresentation(of: CIImage(cvPixelBuffer: image), to: to, format: .RGBA8, colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!) }
            }
            f.start()
            return (f, s)
        }
    }

    func flash(_ name: String, _ p: Projector, _ cams: [(CameraFeed, Seen)], picture: Bool) async throws {
        let shown = Shown()
        p.presented = { asked, sent, there in shown.lock.withLock { shown.at.append([asked, sent, there]) } }
        p.show(.plain(255))
        try await Task.sleep(for: .seconds(0.8))
        if picture { for (f, s) in cams { s.lock.withLock { s.want = folder.appendingPathComponent("\(name)_\(f.device.uniqueID).png") } } }
        try await Task.sleep(for: .seconds(0.5))
        for (_, s) in cams { s.lock.withLock { s.light = [] } }
        var steps: [[Double]] = []
        for i in 0..<14 {
            let grey: UInt8 = i % 2 == 0 ? 0 : 255
            let when = OSAllocatedUnfairLock(initialState: 0.0)
            p.drive { at in
                when.withLock { w -> Projector.Picture? in
                    guard w == 0 else { return nil }
                    w = at
                    return .plain(grey)
                }
            }
            try await Task.sleep(for: .milliseconds(Int.random(in: 430...590)))
            steps.append([when.withLock { $0 }, Double(grey)])
        }
        runs.append(["name": name, "steps": steps, "shown": shown.lock.withLock { shown.at },
                     "cameras": cams.map { f, s in ["id": f.device.uniqueID, "width": f.width, "height": f.height, "fps": f.fps, "restarts": f.restarts, "light": s.lock.withLock { s.light }] as [String: Any] }])
        try save()
        print("\(name) done")
        fflush(stdout)
    }

    func screen() -> NSScreen? { NSScreen.screens.first { CGDisplayIsBuiltin($0.number) == 0 } }
    guard let first = screen() else { throw ProtoError("no projector") }
    let display = first.number, usual = CGDisplayCopyDisplayMode(display)
    if only == "ways" || only == "own" {
        let cams = try cameras((1920, 1080), "420v")
        try await Task.sleep(for: .seconds(2.5))
        for (f, _) in cams { f.hold(exposure: 80, gain: 20) }
        let ways: [(String, Projector.Way)] = [("synced", .init(atOnce: false, lead: 0, synced: true)), ("at once", .init(lead: 0, synced: true)), ("at once, 8 ms before", .init(lead: 0.008, synced: true)), ("at once, 4 ms before", .init(lead: 0.004, synced: true)),
                                               ("at once, 3 buffers", .init(lead: 0, buffers: 3, synced: true)), ("not synced, 6 ms before", .init(lead: 0.006))]
        for (name, w) in only == "own" ? Array(ways.suffix(1)) : ways {
            guard let s = screen() else { break }
            let p = try Projector(s, way: w)
            try await Task.sleep(for: .seconds(0.4))
            try await flash(name, p, cams, picture: false)
            p.close()
        }
        if let s = NSScreen.screens.first(where: { CGDisplayIsBuiltin($0.number) != 0 }) {
            let p = try Projector(s, way: .init(lead: 0.004))
            try await flash("the Mac's own screen", p, cams, picture: false)
            p.close()
        }
        for (f, _) in cams { f.stop() }
        print("lab done")
        fflush(stdout)
        return
    }
    if only == "present", let there = screen() {
        // when pictures reach the display, by how they are sent, one at every refresh and one at every other: a dim field, nothing flashes
        let dim = (0..<8).map { n in Projector.Picture(width: Field.columns, height: Field.rows, pixels: Field(seed: H(Data([UInt8(n)])), colourSeed: H(Data([1]))).pixels(level: 0.25)) }
        var ways: [(String, Projector.Way)] = []
        for lead in [1.0, 3, 5, 8, 14] { for buffers in [2, 3] { ways.append(("\(buffers) buffers, one at a time, \(Int(lead)) ms before", .init(lead: lead / 1000, buffers: buffers))) } }
        for (name, w) in ways {
            for every in [1] {
                let p = try Projector(there, way: w), shown = Shown()
                p.presented = { asked, sent, there in shown.lock.withLock { shown.at.append([asked, sent, there]) } }
                nonisolated(unsafe) var n = 0
                p.drive { _ in
                    n += 1
                    return n % every == 0 ? dim[n / every % dim.count] : nil
                }
                try await Task.sleep(for: .seconds(1.8))
                p.close()
                let all = shown.lock.withLock { shown.at }.dropFirst(30), a = all.filter { $0[2] > 0 }
                func mid(_ v: [Double]) -> String { v.isEmpty ? "-" : { s in String(format: "%5.1f (%5.1f..%5.1f)", s[s.count / 2] * 1e3, s[s.count / 20] * 1e3, s[s.count * 19 / 20] * 1e3) }(v.sorted()) }
                print("\(name), every \(every): sent to shown \(mid(a.map { $0[2] - $0[1] })), shown after its refresh \(mid(a.map { $0[2] - $0[0] })), \(a.count) of \(all.count) shown, \(p.failed) failed, \(p.skipped) skipped")
                fflush(stdout)
                try await Task.sleep(for: .seconds(0.1))
            }
        }
        print("lab done")
        fflush(stdout)
        return
    }
    if only == "exposure", let there = screen() {
        let cams = try cameras((1920, 1080), "420v"), p = try Projector(there)
        try await Task.sleep(for: .seconds(2))
        for tenths in [160, 80, 40, 20, 10, 60, 120] {
            for (f, _) in cams { f.hold(exposure: tenths, gain: 10) }
            try await Task.sleep(for: .seconds(0.3))
            try await flash("exposure \(tenths)", p, cams, picture: false)
            for (f, _) in cams { print("  \(f.device.uniqueID) says \(f.settings["exposure"] ?? -1) gain \(f.settings["gain"] ?? -1)") }
        }
        p.close()
        for (f, _) in cams { f.stop() }
        print("lab done")
        fflush(stdout)
        return
    }
    if only != "camera" {
        let cams = try cameras((1920, 1080), "420v")
        try await Task.sleep(for: .seconds(2.5))
        for (f, _) in cams { f.hold(exposure: 80, gain: 20) }
        let all = CGDisplayCopyAllDisplayModes(display, nil) as? [CGDisplayMode] ?? []
        for (w, h, hz) in [(1920, 1080, 60.0), (1920, 1080, 50), (1280, 720, 60), (1360, 768, 60), (1024, 768, 60), (800, 600, 60), (640, 480, 60), (1920, 1080, 60)] {
            guard let m = all.first(where: { $0.pixelWidth == w && $0.pixelHeight == h && $0.refreshRate == hz && $0.width == w }) else { print("no \(w)x\(h)@\(hz)"); continue }
            CGDisplaySetDisplayMode(display, m, nil)
            try await Task.sleep(for: .seconds(4.5))
            guard let s = screen() else { print("no display after \(w)x\(h)@\(hz)"); try await Task.sleep(for: .seconds(3)); continue }
            let p = try Projector(s)
            try await flash("projector \(w)x\(h)@\(Int(hz))", p, cams, picture: false)
            p.close()
        }
        CGDisplaySetDisplayMode(display, usual, nil)
        for (f, _) in cams { f.stop() }
        try await Task.sleep(for: .seconds(3))
    }
    if only != "projector", let s = screen() {
        let p = try Projector(s)
        for (w, h, kind) in [(1920, 1080, "420v"), (640, 480, "420v"), (640, 480, "yuvs"), (1280, 720, "420v"), (1280, 720, "yuvs"), (2560, 1440, "420v"), (3840, 2160, "420v")] {
            let cams = try cameras((w, h), kind)
            try await Task.sleep(for: .seconds(2.5))
            try await flash("camera \(w)x\(h) \(kind)", p, cams, picture: kind == "420v")
            for (f, _) in cams { f.stop() }
            try await Task.sleep(for: .seconds(0.5))
        }
        p.close()
    }
    print("lab done")
    fflush(stdout)
}
