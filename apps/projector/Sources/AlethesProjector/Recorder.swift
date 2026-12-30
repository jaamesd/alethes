import AlethesCore
import CoreVideo
import Foundation

// One recording: the projector's refreshes ask the session for slots, the cameras' frames go through an encoder each.
final class RigRecorder: @unchecked Sendable {
    let session: FastSession
    private let encoders: [Side: CameraEncoder]
    private let level: Double
    private let slotMs: UInt32
    private var film = Double.infinity
    private let lock = NSLock()
    // Patterns are drawn as they are worked out, on a queue of their own; one that a newer one overtakes is never drawn.
    private let drawing = DispatchQueue(label: "alethes.rig.draw", qos: .userInteractive)
    private var next: Drawing?
    private var drawn: (name: Hash32, picture: Projector.Picture)?
    private var ready = 0, late = 0

    // defaults write dev.boreal.rig notaries -array http://HOST:8777 http://OTHER:8777
    static let standardNotaries = UserDefaults.standard.stringArray(forKey: "notaries") ?? ["http://127.0.0.1:8777", "http://127.0.0.1:8778"]

    // `sizes` as the cameras give them; `turns`: clockwise, to stand them upright, which the files say and the pixels need not wait for
    init(notaries: [String], directory: URL, sizes: [Side: (Int, Int)], turns: [Side: Int] = [:], fps: Double, slotMs: UInt32, level: Double, device: String) async throws {
        var c = FastSession.Config(notaries: notaries.compactMap { URL(string: near($0)) }.map { NotaryEndpoint(url: $0) }, directory: directory)
        c.mode = Proto.modeProjected
        c.emitters = Proto.emitField
        c.slotMs = slotMs
        c.segmentMs = UInt32(max(16, (1000 / fps).rounded(.down)))
        c.device = device
        self.level = level
        self.slotMs = slotMs
        let s = try await FastSession.open(c)
        session = s
        encoders = try Dictionary(uniqueKeysWithValues: Side.allCases.map { side in
            let (w, h) = sizes[side]!
            // cells are small and sharp, and what the examiner looks for is small and sharp
            var e = CameraEncoder.Config(camera: side.camera, width: w, height: h, fps: Int(fps.rounded()), bitrate: Int(Double(w * h) * fps * 0.25))
            (e.lowLatencyRateControl, e.pace, e.turn) = (false, 240, turns[side] ?? 0)
            return (side, try CameraEncoder(e, timeline: s.timeline) { s.frameEncoded($0) })
        })
        s.whenPrepared { [weak self] in self?.draw($0) }
    }

    private func draw(_ d: Drawing) {
        guard lock.withLock({ () -> Bool in
            defer { next = d }
            return next == nil
        }) else { return }
        drawing.async { [self] in
            guard let d = lock.withLock({ () -> Drawing? in
                defer { next = nil }
                return next
            }) else { return }
            let p = picture(d)
            lock.withLock { drawn = (d.name, p) }
        }
    }

    private func picture(_ d: Drawing) -> Projector.Picture { .init(width: Field.columns, height: Field.rows, pixels: d.field().pixels(level: level)) }

    func refresh(_ t: Double) -> Projector.Picture? {
        guard let d = session.slotDue(at: t) else { return nil }
        began(t)
        let done = lock.withLock { () -> Projector.Picture? in
            let hit = drawn?.name == d.name
            (ready, late) = (ready + (hit ? 1 : 0), late + (hit ? 0 : 1))
            return hit ? drawn?.picture : nil
        }
        return done ?? picture(d)
    }

    // the first pattern is up before the film starts
    func began(_ t: Double) { lock.withLock { if film == .infinity { film = t + 0.005 } } }

    func frame(_ image: CVPixelBuffer, _ pts: Double, _ side: Side) {
        guard lock.withLock({ pts >= film }) else { return }
        encoders[side]?.submit(image, pts: pts)
    }

    func close(capture: [String: Any]) async throws -> SessionSummary {
        lock.withLock { film = .greatestFiniteMagnitude }
        session.whenPrepared(nil)
        print("patterns drawn ahead \(ready), at the last moment \(late)")
        for e in encoders.values { await e.finish() }
        var info = capture
        info["rig"] = "projected"
        info["level"] = level
        info["dropped"] = Dictionary(uniqueKeysWithValues: encoders.map { ($0.key.rawValue, $0.value.droppedFrames) })
        return try await session.close(capture: info)
    }
}

// A Mac that calls itself by its own network address can wait a second for an answer; by loopback it does not.
func near(_ address: String) -> String {
    guard var u = URLComponents(string: address), let host = u.host else { return address }
    var first: UnsafeMutablePointer<ifaddrs>?
    guard getifaddrs(&first) == 0 else { return address }
    defer { freeifaddrs(first) }
    for i in sequence(first: first, next: { $0?.pointee.ifa_next }) {
        guard let a = i?.pointee.ifa_addr, a.pointee.sa_family == UInt8(AF_INET) else { continue }
        var name = [CChar](repeating: 0, count: Int(NI_MAXHOST))
        guard getnameinfo(a, socklen_t(a.pointee.sa_len), &name, socklen_t(name.count), nil, 0, NI_NUMERICHOST) == 0 else { continue }
        if String(cString: name) == host {
            u.host = "127.0.0.1"
            return u.string ?? address
        }
    }
    return address
}
