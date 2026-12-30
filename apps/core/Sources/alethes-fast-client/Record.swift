import AlethesCore
import Foundation

private func threadCPU() -> Double {
    var t = timespec()
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t)
    return Double(t.tv_sec) + Double(t.tv_nsec) / 1e9
}

private func processCPU() -> Double {
    var u = rusage()
    getrusage(RUSAGE_SELF, &u)
    func s(_ t: timeval) -> Double { Double(t.tv_sec) + Double(t.tv_usec) / 1e6 }
    return s(u.ru_utime) + s(u.ru_stime)
}

// What the simulated screen shows, and since when.
private final class Screen: @unchecked Sendable {
    private let lock = NSLock()
    private var shown: [(at: Double, drawing: Drawing)] = []
    private(set) var callback: [Double] = []

    func put(_ d: Drawing, at t: Double, took: Double) {
        lock.withLock {
            shown.append((t, d))
            if shown.count > 16 { shown.removeFirst() }
            callback.append(took)
        }
    }

    func mark(at t: Double) -> DrawnMark {
        let d = lock.withLock { shown.last { $0.at <= t }?.drawing }
        // slot numbers are shown plus one, so that zero means nothing was on screen yet
        return DrawnMark(slot: d.map { UInt32($0.slot) + 1 } ?? 0, upper: d?.upperRGB ?? [0, 0, 0], lower: d?.lowerRGB ?? [0, 0, 0])
    }
}

func policy(_ o: Options, notaries: [NotaryEndpoint]) -> Policy {
    let given = o.all("trust").map { s -> Hash32 in
        guard let h = Hash32(hex: s) else { fail("--trust takes 64 hex characters") }
        return h
    }
    var p = Policy(trusted: given + notaries.compactMap(\.key), minNotaries: Int(o.number("min-notaries", 1)))
    p.maxWindowMs = UInt64(o.number("max-window-ms", 5000))
    p.maxReceiptAgeMs = UInt64(o.number("max-receipt-age-ms", 1000))
    p.maxGapMs = UInt64(o.number("max-gap-ms", 0))
    return p
}

func endpoints(_ o: Options) -> [NotaryEndpoint] {
    o.all("notary").map { s in
        guard let u = URL(string: s) else { fail("bad notary URL \(s)") }
        return NotaryEndpoint(url: u)
    }
}

func record(_ o: Options) async throws {
    let notaries = endpoints(o)
    guard !notaries.isEmpty, o.has("out") else { fail("run needs --notary URL and --out DIR") }
    let (w, h) = size(o, "size", "1920x1080")
    let fps = o.number("fps", 30), hz = o.number("hz", 60), seconds = o.number("seconds", 20)
    let cameras = Int(o.number("cameras", 1))
    var c = FastSession.Config(notaries: notaries, directory: URL(fileURLWithPath: o.string("out", "")))
    guard !FileManager.default.fileExists(atPath: c.directory.path) else { fail("\(c.directory.path) already exists") }
    c.slotMs = UInt32(o.number("slot-ms", 33))
    c.segmentMs = UInt32(o.number("segment-ms", 1000 / fps))
    c.device = "alethes-fast-client"
    c.imuBatchMs = o.number("imu-batch-ms", 20)
    c.ownBeacons = !o.has("no-beacons")
    c.staleAfterMs = UInt64(o.number("stale-ms", 2500))
    let session = try await FastSession.open(c)

    let sizes = [(w, h), size(o, "size2", "\(w)x\(h)")]
    let encoders = try Camera.allCases.prefix(cameras).map { camera in
        var e = CameraEncoder.Config(camera: camera, width: sizes[camera.rawValue].0, height: sizes[camera.rawValue].1, fps: Int(fps))
        if o.has("bitrate") { e.bitrate = Int(o.number("bitrate", 0)) }
        e.lowLatencyRateControl = lowLatency(o)
        return try CameraEncoder(e, timeline: session.timeline) { session.frameEncoded($0) }
    }
    let films = encoders.map { SyntheticCamera(width: $0.config.width, height: $0.config.height) }
    let screen = Screen()
    final class Draw: @unchecked Sendable { var cpu = [Double](repeating: 0, count: 2) }
    let draw = Draw()
    let begin = Timeline.now + 0.1
    let cpu0 = processCPU()
    // how long before a refresh its pattern is picked; CADisplayLink calls a whole refresh ahead
    let lead = min(1 / hz, o.number("draw-lead-ms", 1000 / hz) / 1000)
    let display = Metronome("display", period: 1 / hz, start: begin + 1 / hz - lead) { _, due in
        let target = due + lead
        let a = Timeline.now
        if let d = session.slotDue(at: target) { screen.put(d, at: target, took: Timeline.now - a) }
    }
    // Three refreshes later, so that a slot is up before the first frame. The camera runs slightly
    // slow: a phone's two clocks are not locked, and over 20 s every phase between them is met.
    let framePeriod = (1 + o.number("camera-drift", 0.002)) / fps
    let clocks = encoders.indices.map { i in
        Metronome("camera \(i)", period: framePeriod, start: begin + 3 / hz + 0.004) { k, _ in
            let pts = Timeline.now
            guard let image = films[i].frame(k, mark: screen.mark(at: pts)) else { return }
            draw.cpu[i] = threadCPU()
            encoders[i].submit(image, pts: pts)
        }
    }
    let motion = Metronome("imu", period: 0.01, start: begin) { _, due in
        session.imuSamples([IMUSample(t: due, rotation: .zero, acceleration: .zero, gravity: [0, -1, 0], attitude: [0, 0, 0, 1])])
    }
    try await Task.sleep(for: .seconds(seconds))
    let ran = Timeline.now - begin
    clocks.forEach { $0.stop() }
    display.stop()
    motion.stop()
    for e in encoders { await e.finish() }
    let cpu = processCPU() - cpu0
    let s = try await session.close(drain: o.number("drain", 3), capture: ["frame": ["width": w, "height": h, "fps": fps, "codec": "hevc"]])
    try await Collect.add(to: c.directory, notaries: notaries)

    let t = s.traces
    print("session \(s.session.short)  \(encoders.map { "\($0.config.width)x\($0.config.height)" }.joined(separator: " + ")) \(Int(fps)) fps, slot \(c.slotMs) ms, \(String(format: "%.1f", ran)) s")
    print("frames \(t.count) committed, \(encoders.map(\.droppedFrames).reduce(0, +)) dropped, \(encoders.map(\.failedFrames).reduce(0, +)) failed, camera clock late \(clocks.map(\.late).reduce(0, +))")
    print("slots \(s.slots), missed \(s.missedSlots), late \(s.lateSlots), unanchored \(s.unanchoredSlots), display clock late \(display.late)")
    let bytes = t.reduce(0) { $0 + $1.bytes }
    print(String(format: "bytes/s %.2f MB  CPU %.1f%% of one core (synthetic drawing %.1f%% not counted)", Double(bytes) / ran / 1e6,
                 (cpu - draw.cpu.reduce(0, +)) / ran * 100, draw.cpu.reduce(0, +) / ran * 100))
    let ms = { (v: [Double]) in spread(v.map { $0 * 1000 }) }
    print("stage                    min / median / p95 / max, ms")
    print("slotDue call             \(ms(screen.callback))")
    for camera in Camera.allCases.prefix(cameras) {
        print("encode \(camera)".padding(toLength: 25, withPad: " ", startingAt: 0) + ms(t.filter { $0.camera == camera }.map { $0.encoded - $0.submitted }))
    }
    print("mux + hash               \(ms(t.map { $0.hashed - $0.encoded }))")
    print("commit, sign, JSON       \(ms(t.map { $0.queued - $0.hashed }))")
    for n in notaries.indices {
        print("to socket, notary \(n)      \(ms(t.compactMap { f in f.sent[n].map { $0 - f.queued } }))")
        print("receipt back, notary \(n)   \(ms(t.compactMap { f in f.receipted[n].flatMap { r in f.sent[n].map { r - $0 } } }))")
    }
    print("frame in to last receipt \(ms(t.compactMap { f in f.receipted.contains { $0 == nil } ? nil : f.receipted.compactMap { $0 }.max()! - f.submitted }))")
    print("motion: \(s.motionCommits) commits between frames, oldest sample to last receipt \(ms(s.motionLatency))")
    for (url, n) in s.unreceipted where n > 0 { print("note: \(url) left \(n) blocks unreceipted") }
    for n in s.notes { print("note: \(n)") }
    if !o.has("no-join") {
        for camera in Camera.allCases.prefix(cameras) {
            try FastSession.joinVideo(bundle: c.directory, camera: camera, to: c.directory.appendingPathComponent(camera == .primary ? "playback.mp4" : "playback2.mp4"))
        }
    }
}

func verify(_ o: Options) async throws {
    guard let dir = o.plain.first else { fail("verify needs a bundle") }
    var known: [NotaryEndpoint] = []
    for e in endpoints(o) { known.append(try await e.withKey()) }
    let url = URL(fileURLWithPath: dir)
    var r = try Verifier.verify(directory: url, policy: policy(o, notaries: known))
    if o.has("online") { r.add(await Online.checks(try Manifest(directory: url), notaries: known)) }
    if o.has("json") {
        print(String(decoding: try JSONSerialization.data(withJSONObject: r.json, options: [.prettyPrinted, .sortedKeys]), as: UTF8.self))
    } else {
        for c in r.checks { print("  \(c.ok ? "ok  " : "FAIL") \(c.name.padding(toLength: 18, withPad: " ", startingAt: 0)) \(c.detail)") }
        let windows = r.slots.compactMap(\.windowMs)
        if let lo = windows.min(), let hi = windows.max() { print("  forgery window per slot: \(lo)..\(hi) ms over \(r.slots.count) slots, \(r.segments.count) segments") }
        for g in r.gaps { print("  unanchored: slots \(g.fromSlot) to \(g.toSlot), \(g.ms.map { "\($0) ms" } ?? "length unknown")") }
        print(r.ok ? "VERIFIED" : "REJECTED")
    }
    exit(r.ok ? 0 : 1)
}

// Per slot as the verifier reports it, and per moment.
func windows(_ o: Options) throws {
    guard let dir = o.plain.first.map({ URL(fileURLWithPath: $0) }) else { fail("windows needs a bundle") }
    let m = try Manifest(directory: dir)
    let notaries = Set(m.blocks.map(\.block).filter { $0.isKind(.receipt) }.map(\.author))
    let r = Verifier.verify(m, policy: Policy(trusted: Array(notaries))) { _ in nil }
    print("window ms                min / median / p95 / max")
    print("per slot                 \(spread(r.slots.compactMap(\.windowMs).map(Double.init)))")
    for c in Camera.allCases {
        let w = Verifier.momentWindows(m, camera: c).map(Double.init)
        if !w.isEmpty { print("per moment, \(c)".padding(toLength: 25, withPad: " ", startingAt: 0) + spread(w)) }
    }
}
