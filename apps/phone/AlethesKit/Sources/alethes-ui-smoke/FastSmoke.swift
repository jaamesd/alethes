import AlethesCore
import AVFoundation
import AlethesKit
import AlethesUI
import CoreVideo
import Foundation

// Frames with moving detail, so the encoder has real work, handed out from a pool like a camera's.
final class SyntheticFilm: @unchecked Sendable {
    let width: Int
    let height: Int
    private let texture: [UInt8]
    private var pool: CVPixelBufferPool!

    init(width: Int, height: Int) {
        self.width = width
        self.height = height
        var t = [UInt8](repeating: 0, count: (width + 512) * 64)
        var x: UInt32 = 0x9E37_79B9
        for i in t.indices {
            x ^= x << 13
            x ^= x >> 17
            x ^= x << 5
            t[i] = UInt8(96 + 48 * sin(Double(i % (width + 512)) / 41) + Double(x & 31))
        }
        texture = t
        let attributes: [CFString: Any] = [
            kCVPixelBufferPixelFormatTypeKey: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
            kCVPixelBufferWidthKey: width, kCVPixelBufferHeightKey: height,
            kCVPixelBufferIOSurfacePropertiesKey: [:] as [CFString: Any],
        ]
        CVPixelBufferPoolCreate(nil, nil, attributes as CFDictionary, &pool)
    }

    func frame(_ index: Int) -> CVPixelBuffer? {
        var out: CVPixelBuffer?
        guard CVPixelBufferPoolCreatePixelBuffer(nil, pool, &out) == kCVReturnSuccess, let p = out else { return nil }
        CVPixelBufferLockBaseAddress(p, [])
        defer { CVPixelBufferUnlockBaseAddress(p, []) }
        let span = width + 512
        let shift = (index * 7) % 512
        texture.withUnsafeBytes { t in
            let luma = CVPixelBufferGetBaseAddressOfPlane(p, 0)!
            let row = CVPixelBufferGetBytesPerRowOfPlane(p, 0)
            for y in 0..<height {
                memcpy(luma + y * row, t.baseAddress! + ((y + index) % 64) * span + shift, width)
            }
        }
        let chroma = CVPixelBufferGetBaseAddressOfPlane(p, 1)!
        memset(chroma, 128, CVPixelBufferGetBytesPerRowOfPlane(p, 1) * (height / 2))
        return out
    }
}

final class Beat: @unchecked Sendable {
    private let timer: DispatchSourceTimer
    private var n = 0

    init(_ name: String, period: Double, after: Double, _ body: @escaping @Sendable (Int) -> Void) {
        timer = DispatchSource.makeTimerSource(flags: .strict, queue: DispatchQueue(label: name, qos: .userInteractive))
        timer.schedule(deadline: .now() + after, repeating: period, leeway: .microseconds(200))
        timer.setEventHandler { [self] in
            body(n)
            n += 1
        }
        timer.resume()
    }

    func stop() { timer.cancel() }
}

// A recording under the block protocol through the app's own recorder, display layers and
// bundle reader, with synthetic cameras and motion against live notaries.
@MainActor
func runFastSmoke(out dir: URL, notaries urls: [String], seconds: Double, front: (Int, Int), back: (Int, Int)?, slotMs: Int) async throws {
    var failures = 0
    func expect(_ ok: Bool, _ what: String) {
        print("  \(ok ? "ok  " : "FAIL") \(what)")
        if !ok { failures += 1 }
    }
    try? FileManager.default.removeItem(at: dir)
    let found = await FastRecorder.resolve(urls)
    for e in found.errors { print("  note: \(e)") }
    expect(found.notaries.count == urls.count, "\(found.notaries.count) of \(urls.count) notaries gave their key")
    var cfg = FastRecorder.Config(notaries: found.notaries, directory: dir)
    cfg.slotMs = UInt32(slotMs)
    cfg.device = "alethes-ui-smoke"
    let t0 = FastRecorder.hostNow
    let fast = try await FastRecorder.open(cfg)
    print(String(format: "  session %@ open %.0f ms after asking", String(fast.sessionHex.prefix(8)), (FastRecorder.hostNow - t0) * 1000))
    try fast.addCamera(0, width: front.0, height: front.1, fps: 30)
    if let back { try fast.addCamera(1, width: back.0, height: back.1, fps: 30) }
    try await Task.sleep(nanoseconds: 300_000_000)

    let films = [SyntheticFilm(width: front.0, height: front.1)] + (back.map { [SyntheticFilm(width: $0.0, height: $0.1)] } ?? [])
    // the back camera half a frame out of step with the front one
    let cameras = films.enumerated().map { i, film in
        Beat("camera \(i)", period: 1.0 / 30, after: 0.05 + Double(i) / 60) { k in
            let pts = FastRecorder.hostNow
            if let f = film.frame(k) { fast.frame(f, pts: pts, camera: i) }
        }
    }
    let motion = Beat("imu", period: 0.01, after: 0) { k in
        let a = Float(k) * 0.01
        fast.motion(t: FastRecorder.hostNow, rotation: (0.1, sin(a), 0), acceleration: (0, 0, 0.02), gravity: (0, -1, 0), attitude: (0, sin(a / 2), 0, cos(a / 2)))
    }

    let display = PatternDisplay()
    let screen = CGSize(width: 393, height: 852)
    display.resize(screen, scale: 3, insets: AlethesRender.phoneInsets)
    // as the app does when it measures the layout, which also makes the first symbol's set-up cost fall before the recording
    _ = QRCode.symbol(String(repeating: "A", count: 24))
    let start = FastRecorder.hostNow
    // a made-up room: the issued sounds from a speaker 3 ms from the microphone, noise as loud, and the mains
    var room = RoomSound(start: fast.wallMs(start), mains: 60), tail = [Float](repeating: 0, count: 144), heardChunks = 0, sounding: FastDrawing?
    var noise = SystemRandomNumberGenerator()
    fast.info([InfoBlock.place(timeMs: fast.wallMs(start), at: (42.36, -71.06), errorM: 8, heightM: 10, heightErrorM: 5, simulated: false, hPa: 1013)])
    var refresh = 0
    var late = 0
    var cost = [Double]()
    var drawn = [FastDrawing]()
    while Double(refresh) / 60 < seconds {
        let due = start + Double(refresh) / 60
        let wait = due - FastRecorder.hostNow
        if wait > 0 {
            try await Task.sleep(nanoseconds: UInt64(wait * 1e9))
        } else if wait < -1.0 / 60 {
            late += 1
        }
        let a = DispatchTime.now().uptimeNanoseconds
        // as a display link: the callback runs one refresh before the light changes
        if let d = fast.slotDue(at: due + 1.0 / 60) {
            display.show(d, drawQR: true)
            drawn.append(d)
            cost.append(Double(DispatchTime.now().uptimeNanoseconds - a) / 1e6)
        }
        refresh += 1
        // twelve refreshes a chunk of 200 ms, each with the sound of the slot then newest
        if refresh % 12 == 1, sounding == nil { sounding = drawn.last }
        if refresh % 12 == 0, let d = sounding {
            sounding = drawn.last
            let at = start + Double(heardChunks) * IssuedSound.seconds
            let made = IssuedSound.samples(seed: d.soundSeed)
            // it leaves the speaker in the chunk after the one just heard
            var chunk = tail + made.map { $0 * 0.002 }
            tail = Array(chunk.suffix(144))
            chunk.removeLast(144)
            let t0 = Double(heardChunks) * IssuedSound.seconds
            for i in chunk.indices { chunk[i] += Float.random(in: -0.0012...0.0012, using: &noise) + 0.002 * Float(sin(2 * .pi * 120 * (t0 + Double(i) / IssuedSound.rate))) }
            fast.info([InfoBlock.played(slot: d.slot, timeMs: fast.wallMs(at))] + room.push(chunk))
            heardChunks += 1
        }
    }
    fast.info(room.finish())
    // what the layers hold at the end is the last slot: its colours in the two halves, its symbols readable
    if let last = drawn.last, let shot = display.snapshot() {
        let b = Bitmap(shot)
        let l = MirrorLayout(size: screen, scale: 3, modules: display.modules, insets: AlethesRender.phoneInsets)
        let split = Int(l.splitY * 3)
        let texts = Set(QRCode.decode(shot))
        expect(b.at(20, split - 30) == last.upperRGB && b.at(20, split + 30) == last.lowerRGB && b.at(20, 20) == last.upperRGB && b.at(20, b.height - 20) == last.lowerRGB,
               "slot \(last.slot) on the layers: upper half \(last.upperRGB), lower half \(last.lowerRGB), split at \(split) px")
        expect(texts == Set([last.upperQR, last.lowerQR].compactMap { $0 }) && !texts.isEmpty, "both symbols on the layers decode to the slot's texts")
        // every pixel of every patch the examiner is told about: the upper colour above the split, the lower below
        var stray = 0, pixels = 0
        for p in l.patches {
            let want = p.center.y > screen.height / 2 - l.splitY ? last.upperRGB : last.lowerRGB
            let a = l.view(CGPoint(x: p.center.x - p.halfWidth, y: p.center.y + p.halfHeight))
            let c = l.view(CGPoint(x: p.center.x + p.halfWidth, y: p.center.y - p.halfHeight))
            for y in max(0, Int((a.y * 3).rounded(.down)))..<min(b.height, Int((c.y * 3).rounded(.up))) {
                for x in max(0, Int((a.x * 3).rounded(.down)))..<min(b.width, Int((c.x * 3).rounded(.up))) {
                    pixels += 1
                    if b.at(x, y) != want { stray += 1 }
                }
            }
        }
        expect(l.patches.count >= 2 && pixels > 50000 && stray == 0, "the \(l.patches.count) colour patches hold only their half's colour (\(stray) of \(pixels) pixels differ; the two colours \(last.upperRGB == last.lowerRGB ? "happened to be the same" : "differ"))")
        writePNG(shot, dir.deletingLastPathComponent().appendingPathComponent(dir.lastPathComponent + "-screen.png"))
    } else {
        expect(false, "no slot was drawn")
    }
    cameras.forEach { $0.stop() }
    motion.stop()
    let ran = FastRecorder.hostNow - start
    var info = CaptureInfo(deviceModel: "synthetic")
    info.frame = .init(width: front.0, height: front.1, fps: 30, codec: "hevc")
    info.layout = .init(mirror: ScreenMetrics(widthPt: 393, heightPt: 852, scale: 3, ppi: 460, topInsetPt: 59, bottomInsetPt: 34), modules: display.modules)
    info.extra.slotMs = slotMs
    info.extra.commitMs = 33
    info.extra.colourHoldMs = FastRecorder.colourHoldMs
    info.extra.protocolVersion = 2
    let s = try await fast.close(drain: 3) { s in
        info.ptsToWallMs = (s.originHost ?? 0) * 1000 + s.wallOffsetMs
        info.ptsOriginSeconds = s.originHost
        var figures = CaptureInfo.FastFigures(s)
        figures.drawMsMean = cost.isEmpty ? nil : cost.reduce(0, +) / Double(cost.count)
        figures.drawMsMax = cost.max()
        figures.symbolsMade = display.symbolsMade
        info.extra.fast = figures
        return info
    }
    let figures = info.extra.fast!
    for n in s.notes { print("  note: \(n)") }

    let wantFrames = Int(ran * 30)
    let wantSlots = Int(ran * 1000 / max(Double(slotMs), 1000.0 / 30))
    print(String(format: "  %.1f s: frames committed %@, dropped %@, failed %@; %d commits (%d motion only); %.1f MB of video", ran, "\(s.framesCommitted)", "\(s.framesDropped)", "\(s.framesFailed)", s.commits, s.motionCommits, Double(s.bytes.reduce(0, +)) / 1e6))
    print("  slots \(s.slots) of about \(wantSlots): \(s.missedSlots) refreshes without a pattern, \(s.lateSlots) late, \(s.unanchoredSlots) undated; display loop late \(late) times")
    print("  ms as min / median / 95% / max: encode \(s.encodeMs.map { $0.map { "\($0)" } ?? "-" }.joined(separator: " and ")); hash and commit \(s.hashAndCommitMs.map { "\($0)" } ?? "-"); frame in to last receipt \(s.frameToLastReceiptMs.map { "\($0)" } ?? "-"); slotDue call \(s.slotCallMs.map { "\($0)" } ?? "-")")
    let ranked = cost.sorted()
    print(String(format: "  main thread per slot (ask, make one symbol, set the layers): mean %.3f ms, 95%% %.3f ms, max %.3f ms over %d slots (first three %@); %d symbols made", figures.drawMsMean ?? 0, ranked.isEmpty ? 0 : ranked[ranked.count * 95 / 100], figures.drawMsMax ?? 0, cost.count, cost.prefix(3).map { String(format: "%.2f", $0) }.joined(separator: ", "), display.symbolsMade))
    expect(s.framesCommitted[0] >= wantFrames * 95 / 100 && s.framesFailed == [0, 0], "the front camera's frames were committed (\(s.framesCommitted[0]) of about \(wantFrames))")
    if back != nil {
        expect(s.framesCommitted[1] >= wantFrames * 95 / 100, "the back camera's frames were committed (\(s.framesCommitted[1]) of about \(wantFrames))")
    }
    expect(s.slots >= wantSlots * 90 / 100 && s.unanchoredSlots == 0, "a new pattern about every \(max(slotMs, 33)) ms, every one dated by a notary")
    expect((cost.max() ?? 99) < 8, "drawing a slot costs the main thread under half a refresh")
    expect(s.unreceipted.values.allSatisfy { $0 == 0 }, "every block has its receipts: \(s.unreceipted.values.sorted())")
    // slots change one symbol each, in turn, and hold a colour for at least the protocol's 200 ms
    let turns = zip(drawn, drawn.dropFirst()).allSatisfy { $1.slot == $0.slot + 1 && $1.changedSymbol == Int($1.slot % 2) }
    let upperRuns = drawn.reduce(into: [(rgb: [UInt8], n: Int)]()) { r, d in
        if r.last?.rgb == d.upperRGB { r[r.count - 1].n += 1 } else { r.append((d.upperRGB, 1)) }
    }
    expect(turns, "consecutive slots, the symbols taking turns")
    expect(upperRuns.dropFirst().dropLast().allSatisfy { $0.n * max(slotMs, 33) >= 190 }, "the upper colour changed \(upperRuns.count - 1) times, never sooner than 200 ms")

    // the app's reader
    let options = BundleAnalysis.Options(extraTrusted: [], minWitnesses: found.notaries.count)
    FastBundle.forget(dir)
    let c0 = FastRecorder.hostNow
    let summary = BundleAnalysis.summarize(dir: dir, options: options)
    let c1 = FastRecorder.hostNow
    let cachedSummary = BundleAnalysis.summarize(dir: dir, options: options)
    let c2 = FastRecorder.hostNow
    expect(cachedSummary.status == summary.status && cachedSummary.segments == summary.segments && c2 - c1 < (c1 - c0) / 5, String(format: "the gallery's second look is answered from the cache: %.0f ms, then %.1f ms", (c1 - c0) * 1000, (c2 - c1) * 1000))
    guard FastBundle.isFast(dir), let d = BundleAnalysis.analyzeFast(dir: dir, options: options) else {
        expect(false, "the bundle is read as a recording of the block protocol")
        exit(1)
    }
    for c in d.checks { print("    \(c.ok ? "ok  " : "FAIL") \(c.name.padding(toLength: 18, withPad: " ", startingAt: 0)) \(c.detail)") }
    print("  forgery window \(d.windowMin ?? -1)..\(d.windowMax ?? -1) ms, half under \(d.windowMedian ?? -1) ms; \(d.gaps.count) undated stretch(es); \(d.receipts) receipts from \(d.notaries.count) notaries")
    expect(d.ok && d.closed && summary.status == .verified && d.frames == s.framesCommitted && d.partsMissing == 0, "read back: \(summary.status.label), \(d.frames) frames, \(d.slots) patterns, \(summary.durationMs) ms, \(d.partsVerified) parts verified")
    let online = await FastBundle.online(dir, urls: urls)
    for c in online { print("    \(c.ok ? "ok  " : "FAIL") \(c.name.padding(toLength: 18, withPad: " ", startingAt: 0)) \(c.detail)") }
    expect(!online.isEmpty && online.allSatisfy(\.ok), "the notaries' logs agree")
    for (i, url) in [BundleVideo.front(dir), back == nil ? nil : BundleVideo.back(dir)].enumerated() where i == 0 || back != nil {
        if let url, let v = await decodeFrames(url) {
            expect(v.frames == s.framesCommitted[i] && v.width == films[i].width && v.height == films[i].height, "\(url.lastPathComponent): \(v.frames) frames decoded, \(v.width)x\(v.height), \(String(format: "%.2f..%.2f", v.first, v.last)) s")
        } else {
            expect(false, "camera \(i)'s file plays")
        }
    }
    let files = BundleFiles.load(dir: dir)
    let onDisk = (try? FileManager.default.contentsOfDirectory(atPath: dir.appendingPathComponent("parts").path).count) ?? 0
    let plan = files.map { ValidatorClient.plan(bundle: dir, files: $0) }
    expect(files?.session.hex == fast.sessionHex && files?.parts.count == onDisk && plan?.files.count == onDisk + 2, "to send: manifest, capture.json and \(onDisk) parts, \(plan?.totalBytes ?? 0) bytes")
    let imu = (files?.parts ?? []).filter { $0.hasPrefix("imu_") }
    let samples = imu.compactMap { try? Data(contentsOf: dir.appendingPathComponent("parts/\($0)")) }.compactMap(IMUSample.decode).flatMap { $0 }
    let gaps = zip(samples.map(\.t).sorted(), samples.map(\.t).sorted().dropFirst()).map { $1 - $0 }
    expect(samples.count >= Int(ran * 100) * 9 / 10 && (samples.map(\.t).min() ?? -1) >= 0 && (gaps.max() ?? 1) < 0.05, "motion: \(samples.count) samples in \(imu.count) parts, on the files' clock from \(String(format: "%.3f", samples.map(\.t).min() ?? -1)) s, never more than \(String(format: "%.0f", (gaps.max() ?? 0) * 1000)) ms apart")
    expect(CaptureInfo.load(dir: dir)?.extra.fast?.framesCommitted == s.framesCommitted, "capture.json reads back with the recorder's own figures")
    let shots = dir.deletingLastPathComponent().appendingPathComponent("test/graph")
    try? FileManager.default.createDirectory(at: shots, withIntermediateDirectories: true)
    if let g = FastBundle.graph(dir) {
        expect(g.count(.slot) == s.slots && g.count(.commit) == s.framesCommitted[0] && checkLoopGraph(g, name: "graph-fast", out: shots), "the loop graph: \(g.count(.slot)) patterns, \(g.count(.commit)) frame hashes")
    } else {
        expect(false, "the recording has a graph")
    }
    // a part changed on disk: the kept answer stands until someone asks to check again, or the manifest changes
    if let victim = files?.parts.first(where: { $0.hasPrefix("seg_") }) {
        let u = dir.appendingPathComponent("parts/\(victim)")
        let original = try Data(contentsOf: u)
        var bad = original
        bad[bad.count / 2] ^= 1
        try bad.write(to: u)
        let kept = BundleAnalysis.analyzeFast(dir: dir, options: options)
        let again = BundleAnalysis.analyzeFast(dir: dir, options: options, fresh: true)
        expect(kept?.ok == true && again?.ok == false && again?.failed.contains("parts") == true, "a part changed afterwards is caught by a fresh check (\(again?.failed ?? [])), not by the kept answer")
        try original.write(to: u)
        expect(BundleAnalysis.analyzeFast(dir: dir, options: options, fresh: true)?.ok == true, "and with the part restored it verifies again")
    }
    print(failures == 0 ? "FAST OK" : "FAST FAILED (\(failures))")
    exit(failures == 0 ? 0 : 1)
}
