import AlethesKit
import AlethesUI
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

func writePNG(_ image: CGImage, _ url: URL) {
    guard let d = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else { return }
    CGImageDestinationAddImage(d, image, nil)
    CGImageDestinationFinalize(d)
}

func scaled(_ image: CGImage, width: Int) -> CGImage? {
    let h = image.height * width / image.width
    guard let ctx = CGContext(data: nil, width: width, height: h, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return nil }
    ctx.interpolationQuality = .medium
    ctx.draw(image, in: CGRect(x: 0, y: 0, width: width, height: h))
    return ctx.makeImage()
}

// The screen inside a black surround a tenth of its width wide, as the phone's bezel and body,
// with the black sensor housing near its top: 126x37 pt, 11 pt down, on a screen 393 pt wide.
func bezelled(_ image: CGImage) -> CGImage? {
    let b = image.width / 10
    guard let ctx = CGContext(data: nil, width: image.width + 2 * b, height: image.height + 2 * b, bitsPerComponent: 8, bytesPerRow: 0, space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue) else { return nil }
    ctx.setFillColor(CGColor(red: 0, green: 0, blue: 0, alpha: 1))
    ctx.fill(CGRect(x: 0, y: 0, width: ctx.width, height: ctx.height))
    ctx.draw(image, in: CGRect(x: b, y: b, width: image.width, height: image.height))
    let k = Double(image.width) / 393
    let housing = CGRect(x: Double(b) + (393 - 126) / 2 * k, y: Double(b + image.height) - (11 + 37) * k, width: 126 * k, height: 37 * k)
    ctx.addPath(CGPath(roundedRect: housing, cornerWidth: housing.height / 2, cornerHeight: housing.height / 2, transform: nil))
    ctx.fillPath()
    return ctx.makeImage()
}

// The image decoded once into sRGB bytes, top row first.
struct Bitmap {
    let width: Int
    let height: Int
    private var data: [UInt8]

    init(_ image: CGImage) {
        width = image.width
        height = image.height
        data = [UInt8](repeating: 0, count: width * height * 4)
        data.withUnsafeMutableBytes { buf in
            let ctx = CGContext(data: buf.baseAddress, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
            ctx.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        }
    }

    func at(_ x: Int, _ y: Int) -> [UInt8] {
        let i = (y * width + x) * 4
        return Array(data[i..<i + 3])
    }
}

func pixel(_ b: Bitmap, x: Int, y: Int) -> [UInt8] { b.at(x, y) }

// Renders the emitter screen and the graph off screen and checks what the validator relies on.
@MainActor
func runRenderSmoke(bundle: URL, out: URL) throws {
    try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
    var failures = 0
    func expect(_ ok: Bool, _ what: String) {
        print("  \(ok ? "ok  " : "FAIL") \(what)")
        if !ok { failures += 1 }
    }

    // iPhone 16 (iPhone17,3): screen in points at 3x, with the insets of its sensor housing and home indicator
    let screen = CGSize(width: 393, height: 852)
    let scale = 3.0
    let metrics = ScreenMetrics(widthPt: screen.width, heightPt: screen.height, scale: scale, ppi: ScreenMetrics.ppi(model: "iPhone17,3"), topInsetPt: 59, bottomInsetPt: 34)
    let session = Hash32.random()
    func texts(_ index: Int) -> (String, String) {
        let head = Array(session.bytes[0..<4]) + [0, 0, UInt8(index)]
        return (Pattern.base32(head + Array(Hash32.random().bytes[0..<8])), Pattern.base32(head + Array(Hash32.random().bytes[0..<8])))
    }

    var sizesL = Set<Int>(), sizesM = Set<Int>()
    for i in 0..<400 {
        let t = texts(i % 256)
        for text in [t.0, t.1] {
            sizesL.insert(QRCode.symbol(text, level: "L")?.modules ?? 0)
            sizesM.insert(QRCode.symbol(text, level: "M")?.modules ?? 0)
        }
    }
    // 24 characters in 21 modules can only be alphanumeric mode; byte mode would need 25
    expect(sizesL.count == 1 && sizesM == [25] && QRCode.correctionLevel == "L", "QR symbols of 800 random payloads: \(sizesL.sorted()) modules at level L (the level used), \(sizesM.sorted()) at level M")
    let shipped = sizesL.first ?? 0

    // a finder pattern is a 7x7 dark square holding a 5x5 light one holding a 3x3 dark one
    func isFinder(_ s: QRCode.Symbol, _ c0: Int, _ r0: Int) -> Bool {
        (0..<7).allSatisfy { r in
            (0..<7).allSatisfy { c in
                let ring = max(abs(c - 3), abs(r - 3))
                return s.isDark(c0 + c, r0 + r) == (ring != 2)
            }
        }
    }

    let widths = [Int(screen.width * scale), 270, 180, 90, 60, 45]
    var table = [(String, [String])]()
    // level M is not used, but its 25-module layout must hold too in case the level changes
    let cases = [QRCode.correctionLevel, "M"].flatMap { level in Pattern.palette.indices.map { ($0, level) } }
    for (i, level) in cases {
        let colour = Pattern.palette[i]
        let (upperText, lowerText) = texts(i)
        // `img` is the pattern alone, for the pixel checks; `shown` has the stop control too, for the decoding
        guard let pair = QRCode.pair(upperText, lowerText, level: level), let img = AlethesRender.mirrorEmitter(rgb: colour.rgb, upper: pair.upper, lower: pair.lower, size: screen, scale: scale, stop: nil),
              let shown = AlethesRender.mirrorEmitter(rgb: colour.rgb, upper: pair.upper, lower: pair.lower, size: screen, scale: scale, stop: 75) else {
            expect(false, "render \(colour.name)")
            continue
        }
        let modules = pair.upper.modules
        let l = MirrorLayout(width: screen.width, height: screen.height, scale: scale, modules: modules, topInset: metrics.topInsetPt, bottomInset: metrics.bottomInsetPt)
        let mp = l.modulePixels
        if i == 0 {
            print("  level \(level), \(modules) modules, colour to the screen edge beside a symbol \(String(format: "%.1f", l.frames[0].minX / l.module)) modules, \(Int(screen.width))x\(Int(screen.height)) pt at \(Int(scale))x: nominal side \(String(format: "%.1f", l.nominalSide)) pt, module \(mp) px, side drawn \(mp * modules) px, symbols at \(l.frames.map { "(\(Int(($0.minX * scale).rounded())), \(Int(($0.minY * scale).rounded())))" }.joined(separator: " and ")) px")
        }
        let name = "\(colour.name), level \(level)"
        if level == QRCode.correctionLevel { writePNG(shown, out.appendingPathComponent("mirror-\(colour.name).png")) }
        let bm = Bitmap(img)
        let bg = colour.rgb
        let black: [UInt8] = [0, 0, 0]
        var problems = [String]()
        func need(_ ok: Bool, _ what: String) {
            if !ok { problems.append(what) }
        }
        need(bm.width == widths[0] && bm.height == Int(screen.height * scale), "render is \(bm.width)x\(bm.height) px")
        let symbols = [pair.upper, pair.lower]
        need(symbols.allSatisfy { $0.modules == modules } && (level != QRCode.correctionLevel || modules == shipped), "module count")
        need(l.frames.allSatisfy { f in [f.minX, f.minY, f.width].allSatisfy { abs(($0 * scale).rounded() - $0 * scale) < 1e-6 } } && mp * modules <= Int(l.nominalSide * scale), "symbols are not on whole device pixels inside the nominal side")
        need(l.centers[0].x == l.centers[1].x && abs(l.centers[0].x) <= 0.5 / scale && l.centers[0].y > l.centers[1].y, "symbols are not centred across the screen, one above the other")
        // the stop control: bottom centre, inside the safe area, 60 pt or more, the lower symbol's quiet zone clear of it
        let stop = l.stopFrame
        let quiet = stop.minY - l.frames[1].maxY
        need(stop.width >= 60 && stop.height >= 60 && abs(stop.midX - screen.width / 2) <= 0.5 / scale + 1e-9 && stop.maxY <= screen.height - metrics.bottomInsetPt && stop.minY > screen.height * 0.8, "stop control is at \(stop)")
        need(quiet >= MirrorLayout.quietModules * l.module - 1 / scale, "only \(quiet / l.module) modules between the lower symbol and the stop control")
        need(l.frames[0].minY >= metrics.topInsetPt + MirrorLayout.clearFraction * screen.width - 1 / scale, "the upper symbol is \(l.frames[0].minY - metrics.topInsetPt) pt under the sensor housing")
        need(l.overlayArea.minY >= l.frames[0].maxY + 1 && l.overlayArea.maxY <= l.frames[1].minY - 1, "the overlay strip touches a symbol")
        // what the stop control changes: nothing outside its frame, so no pixel of a symbol, its quiet zone or a colour patch
        let withStop = Bitmap(shown)
        var changed = 0, astray = 0
        for y in 0..<bm.height {
            for x in 0..<bm.width where bm.at(x, y) != withStop.at(x, y) {
                changed += 1
                if !stop.contains(CGPoint(x: (Double(x) + 0.5) / scale, y: (Double(y) + 0.5) / scale)) { astray += 1 }
            }
        }
        need(changed > 0 && astray == 0, "\(astray) pixels of the stop control are outside its frame")
        let stopShare = Double(changed) / Double(bm.width * bm.height) * 100
        need(stopShare < 1.0, "the stop control covers \(stopShare)% of the screen")
        need(l.patches.allSatisfy { l.view(CGPoint(x: 0, y: $0.center.y - $0.halfHeight)).y <= stop.minY - MirrorLayout.clearFraction * screen.width + 0.01 }, "a colour patch reaches the stop control")
        if i == 0 {
            print("  stop control \(Int(stop.width)) pt across at (\(String(format: "%.1f", stop.midX)), \(String(format: "%.1f", stop.midY))) pt, \(String(format: "%.2f", stopShare))% of the screen; lower symbol ends \(String(format: "%.1f", quiet)) pt above it (\(String(format: "%.2f", quiet / l.module)) modules); upper symbol starts \(String(format: "%.1f", l.frames[0].minY - metrics.topInsetPt)) pt under the sensor housing inset")
        }
        // top left, top right and bottom left are finders; bottom right is not, which fixes the orientation
        need(symbols.allSatisfy { isFinder($0, 0, 0) && isFinder($0, modules - 7, 0) && isFinder($0, 0, modules - 7) && !isFinder($0, modules - 7, modules - 7) }, "finder patterns are not in the top left, top right and bottom left corners")

        // every pixel of the screen: black where a dark module is, the palette colour everywhere else
        let origins = l.frames.map { (Int(($0.minX * scale).rounded()), Int(($0.minY * scale).rounded())) }
        var wrong = 0
        for y in 0..<bm.height {
            for x in 0..<bm.width {
                var want = bg
                for (s, o) in zip(symbols, origins) {
                    let c = (x - o.0), r = (y - o.1)
                    if c >= 0, r >= 0, c < mp * modules, r < mp * modules, s.isDark(c / mp, r / mp) { want = black }
                }
                if bm.at(x, y) != want { wrong += 1 }
            }
        }
        need(wrong == 0, "\(wrong) pixels differ from the module grid")

        // measured centre of the dark square each predicted finder centre falls in, against the prediction
        var worst = 0.0
        for f in l.finders {
            let v = l.view(f)
            let px = v.x * scale, py = v.y * scale
            let x = Int(px), y = Int(py)
            guard x >= 0, y >= 0, x < bm.width, y < bm.height, bm.at(x, y) == black else {
                need(false, "no finder at (\(px), \(py)) px")
                worst = .infinity
                continue
            }
            var x0 = x, x1 = x, y0 = y, y1 = y
            while x0 > 0, bm.at(x0 - 1, y) == black { x0 -= 1 }
            while x1 < bm.width - 1, bm.at(x1 + 1, y) == black { x1 += 1 }
            while y0 > 0, bm.at(x, y0 - 1) == black { y0 -= 1 }
            while y1 < bm.height - 1, bm.at(x, y1 + 1) == black { y1 += 1 }
            let dot = Int((l.finderDot * scale).rounded()), pad = Int((l.finderPad * scale).rounded())
            need(x1 - x0 + 1 == dot && y1 - y0 + 1 == dot, "finder centre square is \(x1 - x0 + 1)x\(y1 - y0 + 1) px, layout says \(dot)")
            // the light ring: the colour for one module on each side of the square, then dark again
            var a = x0 - 1, b = x1 + 1
            while a > 0, bm.at(a - 1, y) != black { a -= 1 }
            while b < bm.width - 1, bm.at(b + 1, y) != black { b += 1 }
            need(b - a + 1 == pad, "finder light ring is \(b - a + 1) px across, layout says \(pad)")
            worst = max(worst, abs(Double(x0 + x1 + 1) / 2 - px), abs(Double(y0 + y1 + 1) / 2 - py))
        }
        need(worst <= 0.5, "finder centres are off by up to \(worst) px")

        // every pixel a colour patch touches
        var stray = 0
        var patchPixels = 0
        for p in l.patches {
            let a = l.view(CGPoint(x: p.center.x - p.halfWidth, y: p.center.y + p.halfHeight))
            let b = l.view(CGPoint(x: p.center.x + p.halfWidth, y: p.center.y - p.halfHeight))
            for y in max(0, Int((a.y * scale).rounded(.down)))..<min(bm.height, Int((b.y * scale).rounded(.up))) {
                for x in max(0, Int((a.x * scale).rounded(.down)))..<min(bm.width, Int((b.x * scale).rounded(.up))) {
                    patchPixels += 1
                    if bm.at(x, y) != bg { stray += 1 }
                }
            }
        }
        need(stray == 0 && patchPixels > 0, "\(stray) of \(patchPixels) colour patch pixels are not the palette colour")

        // Reflected screen widths in a frame: full size, close up, mirror distance in 4K, and in 1080p.
        // Each half is decoded on its own, so the upper symbol must read as qr and the lower as qr2.
        var row = [String]()
        var decodes = [Bool]()
        for wpx in widths {
            guard let small = wpx == shown.width ? shown : scaled(shown, width: wpx) else { continue }
            let half = small.height / 2
            let up = small.cropping(to: CGRect(x: 0, y: 0, width: small.width, height: half)).map { QRCode.decode($0) } ?? []
            let low = small.cropping(to: CGRect(x: 0, y: half, width: small.width, height: small.height - half)).map { QRCode.decode($0) } ?? []
            let both = Set(QRCode.decode(small)) == [upperText, lowerText]
            // the black body leaves under four modules of colour beside the symbols
            var framed = false
            if let big = bezelled(shown), let shrunk = scaled(big, width: wpx * big.width / shown.width) {
                framed = Set(QRCode.decode(shrunk)) == [upperText, lowerText]
            }
            let u = up == [upperText], d = low == [lowerText]
            let marks: [String] = [u ? "U" : "-", d ? "L" : "-", both ? "+" : "-", framed ? "B" : "-"]
            row.append(marks.joined())
            decodes.append(u && d && both && framed)
        }
        table.append((name, row))
        need(decodes.count == widths.count && decodes[0] && decodes[2], "a symbol does not decode at full size or at 180 px")
        expect(problems.isEmpty, "\(name): two \(modules)-module symbols pixel exact, 6 finder centres within \(String(format: "%.2f", worst)) px, \(patchPixels) colour patch pixels clean\(problems.isEmpty ? "" : " — " + problems.joined(separator: "; "))")
    }
    print("  QR decode by screen width in px, stop control drawn (U upper reads as qr, L lower reads as qr2, + both found in the whole image, B both found with a black surround and sensor housing):")
    print("    " + "colour".padding(toLength: 18, withPad: " ", startingAt: 0) + widths.map { String($0).padding(toLength: 6, withPad: " ", startingAt: 0) }.joined())
    for (name, row) in table {
        print("    " + name.padding(toLength: 18, withPad: " ", startingAt: 0) + row.map { $0.padding(toLength: 6, withPad: " ", startingAt: 0) }.joined())
    }

    var sample = CaptureInfo(deviceModel: "iPhone17,3")
    sample.frame = .init(width: 2160, height: 3840, fps: 30, codec: "hevc")
    sample.screen = .init(metrics)
    let modules = shipped
    sample.layout = .init(mirror: metrics, modules: modules)
    try sample.save(dir: out)
    let lay = sample.layout
    expect(sample.screen?.widthMm == 65.1 && sample.screen?.heightMm == 141.14 && ScreenMetrics.ppi(model: "iPhone13,1") == 476 && ScreenMetrics.ppi(model: "iPhone12,1") == 326
           && lay.qrs?.count == 2 && lay.fiducialsMm?.count == 6 && lay.qrs?[0].modules == modules && (lay.qrs?[0].centerMm[1] ?? 0) > 0 && (lay.qrs?[1].centerMm[1] ?? 0) < 0 && lay.stopControlMm?.count == 3 && (lay.stopControlMm?[1] ?? 0) < (lay.qrs?[1].centerMm[1] ?? 0) - (lay.qrs?[1].sideMm ?? 0) / 2,
           "capture.json for iPhone17,3: screen \(sample.screen?.widthMm ?? 0)x\(sample.screen?.heightMm ?? 0) mm at \(metrics.ppi) ppi, insets \(metrics.topInsetPt)/\(metrics.bottomInsetPt) pt")
    print("  layout: " + ((try? AlethesJSON.encoder().encode(lay)).map { String(decoding: $0, as: UTF8.self) } ?? "?"))
    let bare = CaptureInfo.Layout(mirror: ScreenMetrics(widthPt: screen.width, heightPt: screen.height, scale: scale, ppi: metrics.ppi), modules: modules)
    print("  colour patches without the insets: \(bare.colourPatchesMm ?? [])")
    let off = CaptureInfo.Layout(mirror: metrics, modules: 0)
    expect(off.qrs?.isEmpty == true && off.fiducialsMm?.isEmpty == true && off.colourPatchesMm?.count == 2 && (off.colourPatchesMm?[0][1] ?? 0) > (off.colourSplitMm ?? 99) && (off.colourPatchesMm?[1][1] ?? 99) < (off.colourSplitMm ?? 0) && off.fiducialDotMm == nil,
           "QR emitter off: " + ((try? AlethesJSON.encoder().encode(off)).map { String(decoding: $0, as: UTF8.self) } ?? "?"))

    var hud = RecordHUD()
    hud.segments = 12
    hud.elapsed = 12.4
    hud.lastWindowMs = 913
    hud.tickAgeMs = 210
    hud.witnesses = [.init(short: "37c3b852", received: 13, included: 12, pending: 0, ok: true, tickAgeMs: 210), .init(short: "d0646806", received: 12, included: 11, pending: 1, ok: true, tickAgeMs: 380)]
    // a direct recording draws a preview and the HUD over the pattern, and the stop control: never on a symbol
    let t = texts(9)
    if let pair = QRCode.pair(t.0, t.1), let plain = AlethesRender.mirrorEmitter(rgb: Pattern.palette[5].rgb, upper: pair.upper, lower: pair.lower, size: screen, scale: scale, stop: nil),
       let img = AlethesRender.directEmitter(rgb: Pattern.palette[5].rgb, upper: pair.upper, lower: pair.lower, hud: hud, size: screen, scale: scale) {
        writePNG(img, out.appendingPathComponent("direct-overlay.png"))
        let l = MirrorLayout(size: screen, scale: scale, modules: pair.upper.modules, insets: AlethesRender.phoneInsets)
        let a = Bitmap(plain), b = Bitmap(img)
        let area = l.overlayArea
        var covered = 0, outside = 0, onSymbol = 0
        var nearest = Double.infinity
        for y in 0..<b.height {
            for x in 0..<b.width where a.at(x, y) != b.at(x, y) {
                covered += 1
                let p = CGPoint(x: (Double(x) + 0.5) / scale, y: (Double(y) + 0.5) / scale)
                if !area.contains(p), !l.stopFrame.contains(p) { outside += 1 }
                for f in l.frames {
                    if f.contains(p) { onSymbol += 1 }
                    nearest = min(nearest, max(f.minY - p.y, p.y - f.maxY))
                }
            }
        }
        let share = Double(covered) / Double(b.width * b.height) * 100
        expect(covered > 0 && outside == 0 && onSymbol == 0 && nearest >= 1, "direct overlay changes \(String(format: "%.1f", share))% of the screen, all inside the strip between the symbols or the stop frame, no pixel on a symbol, nearest \(String(format: "%.1f", nearest)) pt from one")
    } else {
        expect(false, "render the direct overlay")
    }

    guard let d = BundleAnalysis.analyze(dir: bundle) else {
        print("unreadable bundle")
        exit(1)
    }
    expect(checkLoopGraph(LoopGraph(d.graph), name: "graph-v1", out: out), "the loop graph of \(bundle.lastPathComponent)")
    print(failures == 0 ? "RENDER OK" : "RENDER FAILED (\(failures))")
    exit(failures == 0 ? 0 : 1)
}

// The chain that bounds each frame: every stretch of film has one, its hops add up, and it never runs backwards.
@MainActor
func checkLoopGraph(_ g: LoopGraph, name: String, out: URL) -> Bool {
    print("  graph: " + LoopGraph.Kind.allCases.map { "\($0.rawValue) \(g.count($0))" }.joined(separator: ", ") + ", \(g.edges.count) links, \(Int(g.endMs)) ms")
    let t0 = Date()
    let model = ChainModel(g)
    let ms = Date().timeIntervalSince(t0) * 1000, chains = model.all.compactMap { $0 }
    let sound = chains.allSatisfy { c in c.hops.allSatisfy { $0 >= 0 } && abs(c.hops.reduce(0, +) - c.total) < 0.001 && c.total > 0 }
    let middle = (0..<4).map { k in chains.map { $0.hops[k] }.sorted()[max(0, chains.count / 2 - 1)] }
    print(String(format: "  graph: %d of %d stretches bounded, typically %.0f ms (%@); %d public sources; made in %.0f ms", chains.count, model.all.count, model.typicalMs ?? -1,
                 zip(Chain.names, middle).map { "\($0) \(Int($1))" }.joined(separator: ", "), model.sources.count, ms))
    guard let img = AlethesRender.chain(model, atMs: (model.endMs - model.startMs) * 0.4) else { return false }
    writePNG(img, out.appendingPathComponent("\(name)-chain.png"))
    return !chains.isEmpty && chains.count >= model.all.count * 9 / 10 && sound
}
