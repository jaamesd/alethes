import AVFoundation
import AlethesKit
import AlethesUI
import CoreImage
import CoreImage.CIFilterBuiltins
import CoreVideo
import Foundation

// A stand-in for a front camera frame, 2160x3840: a dim noisy room, and optionally the phone's
// own screen as a mirror would show it (flipped left to right, small, tilted, slightly soft,
// inside the black body of the phone).
// `drift` moves the room behind the phone, and `offset` the phone, as a hand that is not still does.
func cameraFrame(screen: CGImage?, widthPx: Double = 0, angle: Double = 0, blur: Double = 0, format: OSType = kCVPixelFormatType_32BGRA, frameWidth: Int = 2160, drift: CGPoint = .zero, offset: CGPoint = .zero, context: CIContext) -> CVPixelBuffer? {
    let size = CGRect(x: 0, y: 0, width: frameWidth, height: frameWidth * 16 / 9)
    let noise = CIFilter.randomGenerator().outputImage!
        .applyingFilter("CIColorControls", parameters: [kCIInputSaturationKey: 0.2, kCIInputContrastKey: 0.25, kCIInputBrightnessKey: -0.15])
        .applyingFilter("CIGaussianBlur", parameters: [kCIInputRadiusKey: 2.0])
        .transformed(by: CGAffineTransform(translationX: drift.x, y: drift.y))
    var image = noise.cropped(to: size)
    if let screen {
        var s = CIImage(cgImage: screen)
        let body = CIImage(color: .black).cropped(to: s.extent.insetBy(dx: -70, dy: -70))
        s = s.composited(over: body)
        let k = widthPx / Double(screen.width)
        let centre = CGPoint(x: s.extent.midX, y: s.extent.midY)
        var t = CGAffineTransform(translationX: 0.55 * size.width + offset.x, y: 0.45 * size.height + offset.y)
        t = t.rotated(by: angle * .pi / 180)
        // the mirror swaps left and right
        t = t.scaledBy(x: -k, y: k)
        t = t.translatedBy(x: -centre.x, y: -centre.y)
        s = s.transformed(by: t)
        if blur > 0 {
            s = s.applyingFilter("CIGaussianBlur", parameters: [kCIInputRadiusKey: blur])
        }
        image = s.composited(over: image).cropped(to: size)
    }
    var pb: CVPixelBuffer?
    let attrs = [kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary] as CFDictionary
    guard CVPixelBufferCreate(nil, Int(size.width), Int(size.height), format, attrs, &pb) == kCVReturnSuccess, let pb else { return nil }
    context.render(image, to: pb, bounds: size, colorSpace: CGColorSpace(name: CGColorSpace.sRGB))
    return pb
}

// The detector's reads and a tracker fed with them, as the record controller wires them.
final class Follower: @unchecked Sendable {
    private let lock = Lock()
    private var tracker: SituationTracker
    private var list = [Situation]()
    private var lights = [ScreenMeter.Light]()
    let detector: SituationDetector

    init(detector: SituationDetector, start: Double) {
        self.detector = detector
        tracker = SituationTracker(start: start)
        detector.onRead { [self] r, _ in
            lock.lock()
            if tracker.read(at: r.time, found: r.found, face: r.face) {
                list.append(tracker.situation)
            }
            if let l = r.light {
                lights.append(l)
            }
            let effort = tracker.effort
            lock.unlock()
            detector.effort = effort
        }
    }

    var state: (tracker: SituationTracker, changes: [Situation], lights: [ScreenMeter.Light]) {
        lock.lock()
        defer { lock.unlock() }
        return (tracker, list, lights)
    }
}

// Exercises the search for the session's own QR in camera frames, with synthetic frames.
@MainActor
func runDetectSmoke(out: URL, bundle: URL?) throws {
    try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
    var failures = 0
    func expect(_ ok: Bool, _ what: String) {
        print("  \(ok ? "ok  " : "FAIL") \(what)")
        if !ok { failures += 1 }
    }
    let context = CIContext()
    let screenSize = CGSize(width: 393, height: 852)
    func screen(_ session: Hash32, colour: Int, slot: Int = 5) -> (CGImage, [String])? {
        let head = Array(session.bytes[0..<4]) + [0, 0, UInt8(slot)]
        let texts = [Pattern.base32(head + Array(Hash32.random().bytes[0..<8])), Pattern.base32(head + Array(Hash32.random().bytes[0..<8]))]
        guard let pair = QRCode.pair(texts[0], texts[1]), let img = AlethesRender.mirrorEmitter(rgb: Pattern.palette[colour].rgb, upper: pair.upper, lower: pair.lower, size: screenSize, scale: 3) else { return nil }
        return (img, texts)
    }

    let session = Hash32.random(), other = Hash32.random()
    let target = SituationDetector.Target.session(session)
    guard let (ours, ourTexts) = screen(session, colour: 4), let (theirs, theirTexts) = screen(other, colour: 4) else {
        print("render failed")
        exit(1)
    }
    expect(ourTexts.allSatisfy(target.matches) && !theirTexts.contains(where: target.matches) && !target.matches("HELLO") && !target.matches(String(repeating: "a", count: 24))
           && SituationDetector.Target.texts(Set(QRCode.placeholderTexts)).matches(QRCode.placeholderTexts[1]),
           "a QR text counts as the session's own by its session prefix, whatever the slot")

    // which reflected sizes a frame check can read; the check scales the 4K frame down by two
    let widths = [540.0, 360, 270, 180, 135]
    print("  reflected screen in a 2160x3840 frame, tilted 7 degrees, blur 1.5 px, read at 1080x1920 (2 both symbols read, 1 one, - none):")
    print("    " + "colour".padding(toLength: 10, withPad: " ", startingAt: 0) + widths.map { "\(Int($0)) px".padding(toLength: 8, withPad: " ", startingAt: 0) }.joined())
    var readable = [Double: Int]()
    for (i, colour) in Pattern.palette.enumerated() {
        guard let (img, texts) = screen(session, colour: i) else { continue }
        var row = ""
        for w in widths {
            let n = cameraFrame(screen: img, widthPx: w, angle: 7, blur: 1.5, context: context).map { Set(SituationDetector.read($0)).intersection(texts).count } ?? 0
            row += (n == 0 ? "-" : "\(n)").padding(toLength: 8, withPad: " ", startingAt: 0)
            if n > 0 { readable[w, default: 0] += 1 }
        }
        print("    " + colour.name.padding(toLength: 10, withPad: " ", startingAt: 0) + row)
    }
    expect(readable[270] == Pattern.palette.count && readable[540] == Pattern.palette.count, "every colour is read at 270 px and wider")

    // the same without scaling the frame down, and in a 1080x1920 frame, where the same view is half as wide
    func count(_ title: String, _ widths: [Double], frameWidth: Int, maxSide: Double, blur: Double) {
        var line = ""
        var ms = 0.0, reads = 0
        for w in widths {
            var n = 0
            for i in Pattern.palette.indices {
                guard let (img, texts) = screen(session, colour: i), let f = cameraFrame(screen: img, widthPx: w, angle: 7, blur: blur, frameWidth: frameWidth, context: context) else { continue }
                let t0 = DispatchTime.now().uptimeNanoseconds
                let found = !Set(SituationDetector.read(f, maxSide: maxSide)).isDisjoint(with: texts)
                ms += Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
                reads += 1
                if found { n += 1 }
            }
            line += "\(Int(w)) px: \(n)/\(Pattern.palette.count)   "
        }
        print("  colours with a symbol read, \(title): \(line)\(String(format: "%.0f", ms / Double(max(1, reads)))) ms a read")
    }
    count("2160x3840 frame read at 1080x1920", [180, 135, 110, 90], frameWidth: 2160, maxSide: 1920, blur: 1.5)
    count("2160x3840 frame read at full size ", [180, 135, 110, 90], frameWidth: 2160, maxSide: 3840, blur: 1.5)
    count("1080x1920 frame read at full size ", [135, 90, 68, 55], frameWidth: 1080, maxSide: 1920, blur: 0.75)

    // the starting screen: its placeholder symbols must read too, with the words between them
    if let arming = AlethesRender.armingScreen(size: screenSize), let bare = QRCode.placeholder.flatMap({ AlethesRender.mirrorEmitter(rgb: [255, 255, 255], upper: $0.upper, lower: $0.lower, size: screenSize, scale: 3) }) {
        writePNG(arming, out.appendingPathComponent("arming.png"))
        let placeholders = SituationDetector.Target.texts(Set(QRCode.placeholderTexts))
        let reads = [270.0, 180].map { w in
            cameraFrame(screen: arming, widthPx: w, angle: 7, blur: 1.5, context: context).map { SituationDetector.read($0).filter(placeholders.matches).count } ?? 0
        }
        let l = MirrorLayout(size: screenSize, scale: 3, modules: QRCode.placeholder?.upper.modules ?? 0, insets: AlethesRender.phoneInsets)
        let a = Bitmap(bare), b = Bitmap(arming)
        var text = 0, outside = 0
        for y in 0..<b.height {
            for x in 0..<b.width where a.at(x, y) != b.at(x, y) {
                text += 1
                let p = CGPoint(x: (Double(x) + 0.5) / 3, y: (Double(y) + 0.5) / 3)
                if !l.overlayArea.contains(p), !l.stopFrame.contains(p) { outside += 1 }
            }
        }
        expect(reads.allSatisfy { $0 >= 1 } && text > 0 && outside == 0, "starting screen: placeholder symbols read at 270 px (\(reads[0]) of 2) and 180 px (\(reads[1]) of 2) in a 4K frame; its words stay in the strip between them and its cancel control in the stop frame")
    } else {
        expect(false, "render the starting screen")
    }

    guard let reflected = cameraFrame(screen: ours, widthPx: 270, angle: 7, blur: 1.5, context: context),
          let foreign = cameraFrame(screen: theirs, widthPx: 270, angle: 7, blur: 1.5, context: context),
          let room = cameraFrame(screen: nil, context: context) else {
        print("frame failed")
        exit(1)
    }
    if let img = context.createCGImage(CIImage(cvPixelBuffer: reflected), from: CGRect(x: 0, y: 0, width: 2160, height: 3840)) {
        writePNG(scaled(img, width: 540) ?? img, out.appendingPathComponent("camera-reflected.png"))
    }
    // the camera delivers bi-planar YCbCr, not BGRA
    if let yuv = cameraFrame(screen: ours, widthPx: 270, angle: 7, blur: 1.5, format: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, context: context) {
        expect(!Set(SituationDetector.read(yuv)).isDisjoint(with: ourTexts), "a 4:2:0 bi-planar frame is read like a BGRA one")
    } else {
        expect(false, "4:2:0 frame could not be made")
    }

    // frames offered at 30 a second, as the capture queue would
    func run(_ name: String, _ plan: [(frame: CVPixelBuffer, seconds: Double)]) -> (tracker: SituationTracker, stats: SituationDetector.Stats, slowest: Double, lights: [ScreenMeter.Light]) {
        let d = SituationDetector()
        d.watch(for: target)
        let f = Follower(detector: d, start: 100)
        var t = 100.0
        var slowest = 0.0
        for step in plan {
            for _ in 0..<Int(step.seconds * 30) {
                let t0 = DispatchTime.now().uptimeNanoseconds
                d.offer(step.frame, time: t)
                slowest = max(slowest, Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6)
                t += 1.0 / 30
                Thread.sleep(forTimeInterval: 1.0 / 30)
            }
        }
        Thread.sleep(forTimeInterval: 0.5)
        var (tr, _, lights) = f.state
        tr.finish(at: t)
        let st = d.stats
        let spans = tr.spans.map { String(format: "%@ %.1f..%.1f", $0.situation.rawValue, $0.from - 100, $0.to - 100) }.joined(separator: ", ")
        print("  \(name): \(spans); QR in \(st.seen) of \(st.checked) frames checked of \(st.offered) offered, \(st.skippedBusy) skipped busy, \(String(format: "%.0f", st.meanCheckMs)) ms a check, slowest offer \(String(format: "%.2f", slowest)) ms")
        return (tr, st, slowest, lights)
    }
    func spans(_ r: SituationTracker) -> [Situation] { r.spans.map(\.situation) }

    var r = run("camera on the room for 3 s", [(room, 3)])
    expect(spans(r.tracker) == [.unknown] && r.stats.seen == 0 && r.tracker.qrDrawn, "with nothing read and no face near, the symbols stay up")
    // A screen too small to read once the frame is scaled down is still found, at full size.
    // Which width that is depends on the symbols, so take one this screen reads at only at full size.
    let farWidths = [130.0, 125, 120, 115, 110, 105]
    let far = farWidths.lazy.compactMap { w -> (Double, CVPixelBuffer)? in
        guard let f = cameraFrame(screen: ours, widthPx: w, angle: 7, blur: 1.5, context: context),
              Set(SituationDetector.read(f, maxSide: 1920)).isDisjoint(with: ourTexts), !Set(SituationDetector.read(f, maxSide: .infinity)).isDisjoint(with: ourTexts) else { return nil }
        return (w, f)
    }.first
    if let (w, frame) = far {
        r = run("mirror far away, screen \(Int(w)) px wide", [(frame, 2.5)])
        expect(r.tracker.situation == .reflected, "a reflected screen \(Int(w)) px wide, unreadable at 1080x1920, is found while the situation is open")
    } else {
        expect(false, "no width from 130 to 105 px reads at full size only")
    }
    r = run("camera on the mirror for 2 s", [(reflected, 2)])
    expect(spans(r.tracker) == [.unknown, .reflected] && (r.stats.firstSeen ?? 200) - 100 < 1 && r.tracker.qrDrawn, "the session's QR in view means reflected, within a second")
    expect(!r.lights.isEmpty && r.lights.allSatisfy { $0.level > 0.5 }, "every read of the reflection comes with a measurement of the screen's light (level \(String(format: "%.2f", r.lights.last?.level ?? 0)))")
    r = run("mirror 1.5 s, then the room 3 s", [(reflected, 1.5), (room, 3)])
    expect(spans(r.tracker) == [.unknown, .reflected, .unknown] && r.tracker.qrDrawn, "a while without the QR and it is open again, with the symbols up")
    r = run("another session's screen in the mirror", [(foreign, 3)])
    expect(r.tracker.situation == .unknown && r.stats.seen == 0, "another session's QR does not count")
    expect(r.slowest < 5, "offering a frame never holds the capture queue (slowest \(String(format: "%.2f", r.slowest)) ms)")

    // what the two recordings' faces were like, a look every quarter of a second, or a tenth once direct
    func follow(_ looks: [(found: Bool, face: Double)]) -> SituationTracker {
        var tr = SituationTracker(start: 0), t = 0.0
        for l in looks {
            t += tr.situation == .direct ? 0.1 : 0.25
            tr.read(at: t, found: l.found, face: l.face)
        }
        return tr
    }
    let me = [0.44, 0.42, 0.63, 0.92].map { (false, $0) }, mirror = [0.0, 0.27, 0.30, 0.2].map { (false, $0) }
    expect(follow(me).situation == .direct && !follow(me).qrDrawn, "a face that near means direct, and the symbols go")
    let back = follow(me + mirror)
    expect(back.situation == .unknown && back.qrDrawn && back.drawn[1].from - (0.5 + 0.2) < 0.21, "turned to a mirror whose codes cannot be read yet, they are back after two looks")
    expect(follow(me + mirror + [(true, 0)]).situation == .reflected && follow(me + mirror + [(true, 0)] + me).situation == .direct, "read, it is reflected; and back to the face, direct again")
    expect(follow([(true, 0), (false, 0.5), (true, 0), (false, 0.5)]).situation == .reflected && follow(me + [(false, 0.0), (false, 0.5)]).situation == .direct, "one odd look changes nothing")

    // the screen's light in the picture, and the exposure change it asks for
    func light(_ rgb: [UInt8], gain: Double, format: OSType = kCVPixelFormatType_32BGRA) -> ScreenMeter.Light? {
        guard let pair = QRCode.pair(ourTexts[0], ourTexts[1]), let img = AlethesRender.mirrorEmitter(rgb: rgb.map { UInt8(min(255, Double($0) * gain)) }, upper: pair.upper, lower: pair.lower, size: screenSize, scale: 3),
              let f = cameraFrame(screen: img, widthPx: 270, angle: 7, blur: 1.5, format: format, context: context) else { return nil }
        let found = SituationDetector.find(f).filter { ourTexts.contains($0.text) }
        guard let first = found.first else { return nil }
        return ScreenMeter.measure(f, area: found.dropFirst().reduce(first.box) { $0.union($1.box) })
    }
    if let over = light([255, 255, 255], gain: 1), let amber = light([255, 214, 102], gain: 0.8), let dim = light([128, 170, 255], gain: 0.5), let yuv = light([255, 214, 102], gain: 0.8, format: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange) {
        print(String(format: "  screen light: white at full %.2f (clipped %.0f%%), amber at 0.8 %.2f, the same in 4:2:0 %.2f, blue at 0.5 %.2f", over.level, over.clipped * 100, amber.level, yuv.level, dim.level))
        expect(over.level > 0.97 && over.clipped > 0.2 && abs(amber.level - 0.8) < 0.04 && abs(yuv.level - amber.level) < 0.04 && abs(dim.level - 0.5) < 0.04, "the meter reads the brightest channel of the screen's lit pixels, in BGRA and 4:2:0 frames alike")
        let g = [over, amber, dim].map { ExposurePlanner.gain(for: $0) }
        expect(g[0] == 0.3 && g[1] == nil && (g[2] ?? 0) > 2.5 && (g[2] ?? 9) < 3.2, "exposure: down to 0.3x when clipping, leave alone at 80%, raise by \(String(format: "%.1f", g[2] ?? 0))x when the screen sits at 50%")
    } else {
        expect(false, "measure the screen's light")
    }
    checkMirrorMeter(expect)
    let limits = ExposurePlanner.Limits(minDuration: 1.0 / 50000, minISO: 25, maxISO: 2000)
    let cases: [(Double, Double, Double)] = [(1.0 / 30, 400, 1), (1.0 / 60, 50, 1), (1.0 / 30, 2000, 1), (1.0 / 500, 25, 0.5), (1.0 / 50000, 25, 0.5)]
    var lines = [String]()
    var good = true
    for (d, iso, gain) in cases {
        let n = ExposurePlanner.split(duration: d, iso: iso, gain: gain, limits: limits)
        let wanted = d * iso * gain, got = n.duration * n.iso
        let reachable = wanted <= limits.maxDuration * limits.maxISO && wanted >= limits.minDuration * limits.minISO
        good = good && n.duration <= limits.maxDuration + 1e-9 && n.iso <= limits.maxISO && n.iso >= limits.minISO && (!reachable || abs(got / wanted - 1) < 1e-6) && (n.duration <= limits.preferredMaxDuration + 1e-9 || n.iso == limits.maxISO)
        lines.append(String(format: "1/%.0f s ISO %.0f x%.1f -> 1/%.0f s ISO %.0f", 1 / d, iso, gain, 1 / n.duration, n.iso))
    }
    print("  exposure split: " + lines.joined(separator: "; "))
    expect(good, "exposure time never exceeds 1/60 s, stays at 1/120 s or under while ISO has room, and the product is kept where the limits allow")

    // a burst faster than frames can be read: all but the one being read are skipped
    let d = SituationDetector(interval: 0)
    d.watch(for: target)
    for i in 0..<12 {
        d.offer(reflected, time: Double(i) / 30)
    }
    Thread.sleep(forTimeInterval: 1.0)
    let st = d.stats
    expect(st.offered == 12 && st.checked + st.skippedBusy == 12 && st.skippedBusy >= 10 && st.checked >= 1, "a burst of 12 frames: \(st.checked) read, \(st.skippedBusy) skipped while busy")
    let off = SituationDetector()
    off.watch(for: nil)
    off.offer(reflected, time: 0)
    Thread.sleep(forTimeInterval: 0.2)
    expect(off.stats.offered == 0, "with nothing to look for, frames are ignored")

    // what the recordings browser shows for each value of detected_situation
    if let bundle, var info = CaptureInfo.load(dir: bundle) ?? Optional(CaptureInfo(deviceModel: "iPhone17,3")) {
        let fm = FileManager.default
        for (value, seen, wantLabel, wantNote) in [("reflected", 31, "Reflected", "read this session's own QR codes in 31 of the 40"), ("direct", 0, "Direct", "did not read"), ("unknown", 0, "Not detected", "switched off"), ("", 0, "Reflected (declared)", "chosen by hand")] {
            let dir = out.appendingPathComponent("situation-\(value.isEmpty ? "absent" : value)")
            try? fm.removeItem(at: dir)
            try fm.copyItem(at: bundle, to: dir)
            info.detectedSituation = value.isEmpty ? nil : value
            var st = CaptureInfo.SituationStats()
            st.framesChecked = 40
            st.framesWithQR = seen
            st.firstSeenPtsSeconds = seen > 0 ? 585628.9 : nil
            st.beforeRecording = value == "reflected" ? "reflected" : "unknown"
            info.extra.situation = value.isEmpty ? nil : st
            try info.save(dir: dir)
            let raw = (try? JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent(CaptureInfo.fileName)))) as? [String: Any]
            let d = BundleAnalysis.analyze(dir: dir)
            let label = d?.summary.situationLabel ?? "?"
            let note = d.map(situationNote) ?? "?"
            expect(raw?["detected_situation"] as? String == (value.isEmpty ? nil : value) && label == wantLabel && note.contains(wantNote), "capture.json detected_situation \(value.isEmpty ? "absent" : "\"\(value)\"") shows as \"\(label)\": \(note)")
        }
    }

    print(failures == 0 ? "DETECT OK" : "DETECT FAILED (\(failures))")
    exit(failures == 0 ? 0 : 1)
}

// The meter against a made-up mirror. `share` is the exposure the screen needs at full display over the room's. The picture
// follows a change slowly, as an iPhone's does, and the codes read up to twelve times over what the screen needs.
private func checkMirrorMeter(_ expect: (Bool, String) -> Void) {
    struct Run {
        var settled = Double.infinity, darkest = 0.0, changes = 0, unread = 0.0
        var end = 0.0, brightness = 1.0, share = 0.0
    }
    func run(share: Double, room: Double, first: Double? = nil, power: Double = 1.6, mirror: ClosedRange<Double> = 1...10, until: Double = 10) -> Run {
        var m = MirrorMeter(share: first), e = room, b = 1.0, seen = log2(room), changed = -9.0, out = Run(), lost = -9.0
        m.room = room
        for i in 0...Int(until / 0.05) {
            let t = Double(i) * 0.05
            let shown = mirror.contains(t), at = share * room / pow(b, power)
            seen += (log2(e) - seen) * (1 - exp(-0.05 / 0.3))
            guard i % 5 == 0 else { continue }
            let linear = shown ? pow(0.8, 2.2) * pow(2, seen) / at : 0, level = min(1, pow(linear, 1 / 2.2))
            let found = shown && pow(2, seen) < at * 12 && level > 0.15, clipped = level >= 1
            if found { lost = t }
            if shown {
                if !found { out.unread += 0.25 }
                if !clipped, abs(level - 0.8) <= 0.07 { out.settled = min(out.settled, t - mirror.lowerBound) }
            }
            out.darkest = min(out.darkest, log2(e / room))
            let r = SituationDetector.Read(time: t, found: found, area: nil, light: found ? .init(level: level, clipped: clipped ? 0.5 : 0) : nil, blown: shown && clipped, fullSize: true, ms: 0)
            if let v = m.read(r, t - lost < SituationTracker.lostAfterSeconds ? .reflected : .unknown, exposure: e, brightness: b, changedAt: changed, at: t),
               t - changed >= (v.urgent ? ExposurePlanner.minSecondsWhileClipping : MirrorMeter.settleSeconds), abs(log2(v.gain)) >= 0.1 || abs(v.brightness - b) > 0.01 {
                (e, b, changed) = (e * v.gain, v.brightness, t)
                out.changes += 1
            }
        }
        (out.end, out.brightness, out.share) = (log2(e / room), b, m.share)
        return out
    }
    func show(_ r: Run) -> String { String(format: "settled after %.2f s, at most %.1f stops under the room, %d changes, display %.2f, codes unread %.2f s", r.settled, -r.darkest, r.changes, r.brightness, r.unread) }
    // room exposure and the screen's share of it, as measured in recordings
    for (name, share, room) in [("bright bathroom", 1.0 / 290, 4.3), ("dark room", 1.0 / 80, 31.7), ("lamp-lit room", 1.0 / 60, 16.7), ("dim screen", 1.0 / 25, 31.7)] {
        for power in [1.3, 1.6, 2.2] {
            let r = run(share: share, room: room, power: power), again = run(share: share, room: room, first: r.share, power: power)
            // at the limit the screen may stay too bright
            let ok = r.darkest < -4.5 || (r.settled <= 3 && again.settled <= 1.5)
            expect(ok && min(r.darkest, again.darkest) >= -4.6 && r.unread <= 0.5 && r.changes <= 5, "\(name), display power \(power): \(show(r)); the next time \(show(again))")
        }
    }
    let day = run(share: 0.8, room: 1)
    expect(day.changes <= 3 && day.darkest >= -1.6, "a screen no brighter than the room: \(show(day))")
    let gone = run(share: 1.0 / 80, room: 20, mirror: 1...4)
    expect(gone.brightness == 1, "the mirror gone, the display is back to full")
    // a lamp: blown out and never a code
    var m = MirrorMeter(share: nil), e = 30.0, dark = 0.0, changed = -9.0, b = 1.0
    m.room = e
    for t in stride(from: 0.0, to: 10, by: 0.25) {
        if e < 5 { dark += 0.25 }
        let r = SituationDetector.Read(time: t, found: false, area: nil, light: nil, blown: e > 5, fullSize: true, ms: 0)
        if let v = m.read(r, .unknown, exposure: e, brightness: b, changedAt: changed, at: t) { (e, b, changed) = (e * v.gain, v.brightness, t) }
    }
    expect(dark < 4 && abs(e - 30) < 0.01 && b == 1, "a lamp costs a short look now and then (\(dark) s in 10) and the exposure comes back")
}

// What the record screen would have done over a recorded film: `session` is the start of its id, in hex.
func replaySituation(_ film: URL, session: String) async throws {
    let asset = AVURLAsset(url: film)
    let track = try await asset.loadTracks(withMediaType: .video)[0]
    let turned = try await track.load(.preferredTransform).b != 0
    let reader = try AVAssetReader(asset: asset)
    let out = AVAssetReaderTrackOutput(track: track, outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange])
    reader.add(out)
    reader.startReading()
    guard let id = Hash32(hex: session + String(repeating: "0", count: 64 - session.count)) else { return }
    let d = SituationDetector()
    d.watch(for: .session(id))
    d.turn = turned ? 90 : 0
    let f = Follower(detector: d, start: 0)
    var end = 0.0
    var n = 0, blown = [String]()
    while let s = out.copyNextSampleBuffer() {
        end = CMSampleBufferGetPresentationTimeStamp(s).seconds
        if n % 15 == 0, let b = CMSampleBufferGetImageBuffer(s), ScreenMeter.patch(b) >= ScreenMeter.screenPatch { blown.append(String(format: "%.2f", end)) }
        n += 1
        d.offer(s)
        // as if reading took no time
        while d.isBusy { usleep(200) }
    }
    usleep(200_000)
    var tr = f.state.tracker
    tr.finish(at: end)
    let show = { (x: [SituationTracker.Span], name: Bool) in x.map { String(format: "%@%.1f-%.1f", name ? $0.situation.rawValue + " " : "", $0.from, $0.to) }.joined(separator: ", ") }
    print("a blown-out patch the size of a screen at: \(blown.joined(separator: " "))")
    print("situation: \(show(tr.spans, true))\ncodes up: \(show(tr.drawn, false))\nread in \(d.stats.seen) of \(d.stats.checked) looks, \(Int(d.stats.meanCheckMs)) ms each")
}
