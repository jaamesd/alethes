import AVFoundation
import AlethesKit
import AlethesUI
import CoreImage
import Foundation

// A SplitMix64, so every run films the same screens.
struct Seeded: RandomNumberGenerator {
    var state: UInt64
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}

// Sensor noise for a 4:2:0 frame: on the brightness plane, different in every frame, around zero.
final class Grain {
    private let table: [Int16]

    init(sigma: Double) {
        var rng = Seeded(state: 7)
        // four uniform numbers make a bell near enough
        table = (0..<(1 << 20)).map { _ in
            let u = (0..<4).reduce(0.0) { a, _ in a + Double(rng.next() % 10_000) / 10_000 } - 2
            return Int16((u * sigma / 0.5774).rounded())
        }
    }

    func add(to pb: CVPixelBuffer, frame: Int) {
        CVPixelBufferLockBaseAddress(pb, [])
        defer { CVPixelBufferUnlockBaseAddress(pb, []) }
        guard let base = CVPixelBufferGetBaseAddressOfPlane(pb, 0) else { return }
        let w = CVPixelBufferGetWidthOfPlane(pb, 0), h = CVPixelBufferGetHeightOfPlane(pb, 0), stride = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
        table.withUnsafeBufferPointer { t in
            for y in 0..<h {
                let row = base.advanced(by: y * stride).assumingMemoryBound(to: UInt8.self)
                let start = (frame &* 7919 &+ y &* 104_729) % (t.count - w)
                for x in 0..<w {
                    row[x] = UInt8(max(0, min(255, Int16(row[x]) + t[start + x])))
                }
            }
        }
    }
}

// How low the front camera's bit rate can go before the screen's QR codes stop reading in the
// recorded frames: the screen as a mirror shows it, small, in a 4K frame that is not held still,
// changing one symbol every frame as a recording does, through the recorder's own encoder.
@MainActor
func runBitrateSmoke(out: URL, widths: [Double], rates: [Double], frames: Int, grain: Double) async throws {
    try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
    let context = CIContext()
    let palette = fastPalette()
    let alphabet = Array("ABCDEFGHIJKLMNOPQRSTUVWXYZ234567")
    let display = PatternDisplay()
    display.resize(CGSize(width: 393, height: 852), scale: 3, insets: AlethesRender.phoneInsets)
    let (w, h, fps) = (2160, 3840, 30)
    let noise = grain > 0 ? Grain(sigma: grain) : nil

    // frame k of the film at a screen width: its picture and the two texts on the screen in it
    func film(_ width: Double) -> (frame: (Int) -> CVPixelBuffer?, texts: () -> [[String]]) {
        var rng = Seeded(state: 42)
        var upper = "", lower = ""
        var colours = (0, 1)
        var shown = [[String]]()
        func text() -> String { String((0..<24).map { _ in alphabet[Int(rng.next() % 32)] }) }
        let frame: (Int) -> CVPixelBuffer? = { k in
            if k == 0 { lower = text() }
            if k % 2 == 0 { upper = text() } else { lower = text() }
            // each half holds its colour for 200 ms, the halves changing in turn
            if k % 12 == 0 { colours.0 = Int(rng.next() % 8) }
            if k % 12 == 6 { colours.1 = Int(rng.next() % 8) }
            shown.append([upper, lower])
            display.show(FastDrawing(slot: UInt64(k), upperRGB: palette[colours.0], lowerRGB: palette[colours.1], upperQR: upper, lowerQR: lower, changedSymbol: k % 2), drawQR: true)
            guard let screen = display.snapshot() else { return nil }
            let a = Double(k) / Double(fps) * 2 * .pi
            let f = cameraFrame(screen: screen, widthPx: width, angle: 7 + 2 * sin(a * 0.7), blur: 1.5, format: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, frameWidth: w,
                                drift: CGPoint(x: Double(k) * 5, y: Double(k) * 3), offset: CGPoint(x: 60 * sin(a * 0.5), y: 40 * cos(a * 0.4)), context: context)
            if let f { noise?.add(to: f, frame: k) }
            return f
        }
        return (frame, { shown })
    }
    func read(_ buffer: CVPixelBuffer, _ texts: [String]) -> Int {
        Set(SituationDetector.find(buffer, maxSide: .infinity).map(\.text)).intersection(texts).count
    }

    var failures = 0
    print("  \(w)x\(h), \(fps) fps, \(frames) frames, sensor noise of \(grain) levels (standard deviation, of 255) on every frame; a frame counts when Vision reads both of the screen's symbols in it at full size")
    for width in widths {
        // what there is to lose: the same frames before any encoding
        let raw = film(width)
        var rawBoth = 0, rawAny = 0
        var buffers = [CVPixelBuffer]()
        for k in 0..<frames {
            guard let f = raw.frame(k) else { continue }
            buffers.append(f)
        }
        let texts = raw.texts()
        if let first = buffers.first, let cg = context.createCGImage(CIImage(cvPixelBuffer: first), from: CGRect(x: 0, y: 0, width: w, height: h)) {
            writePNG(cg, out.appendingPathComponent(String(format: "screen%.0f-frame0.png", width)))
        }
        for (k, f) in buffers.enumerated() {
            let n = read(f, texts[k])
            rawBoth += n == 2 ? 1 : 0
            rawAny += n >= 1 ? 1 : 0
        }
        print(String(format: "  screen %.0f px wide (a module is %.1f px): before encoding both symbols read in %d of %d frames, at least one in %d", width, width * Double(MirrorLayout(size: CGSize(width: 393, height: 852), scale: 3, modules: display.modules, insets: AlethesRender.phoneInsets).frames.first?.width ?? 0) / 393 / Double(display.modules + 8), rawBoth, frames, rawAny))
        var lowest: Double?
        var lowestMade = 0.0
        var broken = false
        for rate in rates.sorted(by: >) {
            let file = out.appendingPathComponent(String(format: "screen%.0f-%.1fM.mp4", width, rate))
            let made = try await encodeOffline(width: w, height: h, fps: fps, bitrate: Int(rate * 1e6), frames: buffers.count, to: file) { buffers[$0] }
            let asset = AVURLAsset(url: file)
            guard let track = try await asset.loadTracks(withMediaType: .video).first, let reader = try? AVAssetReader(asset: asset) else {
                print("    \(rate) Mbit/s: the file does not open")
                failures += 1
                continue
            }
            let output = AVAssetReaderTrackOutput(track: track, outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange])
            reader.add(output)
            reader.startReading()
            var both = 0, any = 0, k = 0, lateBoth = 0
            while let sb = output.copyNextSampleBuffer() {
                guard let pb = CMSampleBufferGetImageBuffer(sb), k < texts.count else { continue }
                let n = read(pb, texts[k])
                both += n == 2 ? 1 : 0
                any += n >= 1 ? 1 : 0
                // the second half, once the rate control has settled
                lateBoth += n == 2 && k >= frames / 2 ? 1 : 0
                k += 1
            }
            let actual = Double(made.bytes) * 8 / (Double(buffers.count) / Double(fps)) / 1e6
            // as good as the frames were before encoding, give or take one in twenty
            let holds = k == buffers.count && both >= rawBoth - max(2, rawBoth / 10)
            print(String(format: "    %5.1f Mbit/s asked, %5.1f made, %d keyframes: both symbols in %d of %d frames (%d of %d in the second half), at least one in %d%@", rate, actual, made.keyframes, both, k, lateBoth, frames - frames / 2, any, holds ? "" : "   <- lost"))
            if holds, !broken {
                lowest = rate
                lowestMade = actual
            } else {
                broken = true
            }
            try? FileManager.default.removeItem(at: file)
        }
        print(lowest.map { String(format: "  screen %.0f px: reads as well as before encoding (within a tenth) down to %.1f Mbit/s asked, %.1f made", width, $0, lowestMade) } ?? String(format: "  screen %.0f px: lost at every rate tried", width))
        if let floor = lowest, floor > 16 { failures += 1 }
        if lowest == nil, rawBoth > frames / 2 { failures += 1 }
    }
    print(failures == 0 ? "BITRATE OK" : "BITRATE FAILED (\(failures))")
    exit(failures == 0 ? 0 : 1)
}
