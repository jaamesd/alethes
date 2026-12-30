import AlethesKit
import AlethesUI
import CoreGraphics
import Foundation

func percentile(_ v: [Double], _ p: Double) -> Double {
    guard !v.isEmpty else { return 0 }
    let s = v.sorted()
    return s[min(s.count - 1, Int(Double(s.count) * p))]
}

// How fast a new pair of symbols can be made and swapped in, and whether a display refresh is
// ever missed at slot lengths far below today's.
@MainActor
func runPatternSmoke(out: URL) async throws {
    var failures = 0
    func expect(_ ok: Bool, _ what: String) {
        print("  \(ok ? "ok  " : "FAIL") \(what)")
        if !ok { failures += 1 }
    }
    let session = Hash32.random()
    func text(_ i: Int) -> String {
        Pattern.base32(Array(session.bytes[0..<4]) + [UInt8(i >> 16 & 255), UInt8(i >> 8 & 255), UInt8(i & 255)] + Array(Hash32.random().bytes[0..<8]))
    }

    // making one symbol: the module grid from the generator, then its one-pixel-per-module image
    var grid = [Double](), image = [Double]()
    for i in 0..<1000 {
        let t = text(i)
        let t0 = DispatchTime.now().uptimeNanoseconds
        let s = QRCode.symbol(t)
        let t1 = DispatchTime.now().uptimeNanoseconds
        let img = s?.image
        let t2 = DispatchTime.now().uptimeNanoseconds
        if s == nil || img == nil { failures += 1 }
        grid.append(Double(t1 - t0) / 1e6)
        image.append(Double(t2 - t1) / 1e6)
    }
    func line(_ v: [Double]) -> String { String(format: "mean %.3f, 95%% %.3f, max %.3f ms", v.reduce(0, +) / Double(v.count), percentile(v, 0.95), v.max() ?? 0) }
    print("  one symbol, \(QRCode.generatorName): module grid \(line(grid)); image \(line(image))")
    expect(percentile(grid, 0.95) + percentile(image, 0.95) < 4, "a symbol is made in well under a quarter of a 60 Hz refresh")

    // the layers the phone shows must be the same picture, pixel for pixel, as the drawn reference
    let size = CGSize(width: 393, height: 852)
    var differing = -1
    var hidden = -1
    // the two paths name the colour in different colour spaces, so a channel may be a few steps off
    func count(_ a: Bitmap, _ b: Bitmap) -> Int {
        guard a.width == b.width, a.height == b.height else { return -1 }
        return (0..<a.height).reduce(0) { n, y in n + (0..<a.width).filter { x in zip(a.at(x, y), b.at(x, y)).contains { abs(Int($0) - Int($1)) > 12 } }.count }
    }
    if let pair = QRCode.pair(text(1), text(2)), let reference = AlethesRender.mirrorEmitter(rgb: [102, 230, 255], upper: pair.upper, lower: pair.lower, size: size, scale: 3, stop: nil),
       let plain = AlethesRender.mirrorEmitter(rgb: [102, 230, 255], upper: nil, lower: nil, size: size, scale: 3, stop: nil) {
        let d = PatternDisplay()
        d.resize(size, scale: 3, insets: AlethesRender.phoneInsets)
        d.setColour([102, 230, 255], animated: false)
        d.setSymbols(upper: pair.upper.image, lower: pair.lower.image, modules: pair.upper.modules)
        if let shot = d.snapshot() {
            writePNG(shot, out.appendingPathComponent("layers.png"))
            let a = Bitmap(reference), b = Bitmap(shot)
            differing = count(a, b)
            print("  background drawn \(a.at(5, 5)), layers \(b.at(5, 5))")
        }
        d.setQRVisible(false)
        if let shot = d.snapshot() {
            hidden = count(Bitmap(plain), Bitmap(shot))
        }
    }
    expect(differing == 0, "the pattern's layers match the drawn reference at 1179x2556: \(differing) pixels differ")
    expect(hidden == 0, "with the symbols hidden the screen is plain colour: \(hidden) pixels differ")

    // a recording's pattern loop on a 60 Hz clock, against a local witness
    for (slotMs, refreshes) in [(33, 2), (17, 1)] as [(UInt32, Int)] {
        let w = LocalWitness(label: "local")
        var cfg = SessionEngine.Config(mode: Proto.modeMirror, emitters: 3, slotMs: slotMs, segmentMs: 400, device: "alethes-ui-smoke")
        cfg.minSlotMs = 1
        let dir = out.appendingPathComponent("pattern-\(slotMs)")
        try? FileManager.default.removeItem(at: dir)
        let engine = try SessionEngine(config: cfg, witnesses: [w], dir: dir)
        w.subscribe { engine.ingest($0) }
        w.start(tickMs: 50)
        try await engine.open()
        let pipeline = PatternPipeline(engine: engine, drawQR: true)
        let display = PatternDisplay()
        let start = ClockMap.hostNow
        var frame = 0
        var shown = 0
        var late = 0
        var lastIndex: UInt32?
        var swap = [Double]()
        var colours = Set<UInt32>()
        pipeline.prepare()
        // five seconds of refreshes; a slot every `refreshes` of them
        while frame < 300 {
            let due = start + Double(frame) / 60
            let wait = due - ClockMap.hostNow
            if wait > 0 {
                try await Task.sleep(nanoseconds: UInt64(wait * 1e9))
            } else if wait < -1.0 / 60 {
                late += 1
            }
            let t0 = DispatchTime.now().uptimeNanoseconds
            if frame % refreshes == 0 {
                if let r = pipeline.take() {
                    engine.slotDisplayed(index: r.slot.slot.index, tMs: nowMs())
                    display.show(r, drawQR: true)
                    if let l = lastIndex, r.slot.slot.index != l + 1 { failures += 1 }
                    lastIndex = r.slot.slot.index
                    colours.insert(r.slot.colourSlot)
                    shown += 1
                }
            }
            // ask one refresh ahead of the next slot
            if (frame + 1) % refreshes == 0 {
                pipeline.prepare()
            }
            swap.append(Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6)
            frame += 1
        }
        w.stop()
        let st = pipeline.stats
        let wanted = 300 / refreshes
        print(String(format: "  slot every %d refresh(es) (%.1f ms) for 5 s: %d of %d slots shown, %d refreshes without a ready pattern, %d refreshes the loop itself ran late; made in mean %.3f, max %.3f ms off the main thread; main thread per refresh mean %.3f, max %.3f ms; %d colours (one per %d slots)", refreshes, 1000.0 / 60 * Double(refreshes), shown, wanted, st.notReady, late, st.meanMs, st.maxMs, swap.reduce(0, +) / Double(swap.count), swap.max() ?? 0, colours.count, engine.config.slotMs >= 400 ? 1 : Int(SessionClock.slotsPerColour(slotSeconds: Double(slotMs), holdSeconds: 400))))
        expect(shown >= wanted - 2 && st.notReady <= 2, "no more than two refreshes missed at one slot per \(refreshes) refresh(es)")
        expect((swap.max() ?? 0) < 4, "showing a ready pattern costs the main thread under 4 ms")
    }
    print(failures == 0 ? "PATTERN OK" : "PATTERN FAILED (\(failures))")
    exit(failures == 0 ? 0 : 1)
}
