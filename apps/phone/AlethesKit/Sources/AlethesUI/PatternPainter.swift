import CoreGraphics
import Foundation
import IOSurface
import Metal
import QuartzCore

// Puts a recording's patterns on the glass one refresh sooner than layers can. iOS composes layers after the refresh
// they are handed over for and shows them at the next; a frame painted through a Metal display link that asks for a
// single frame of latency is shown at that refresh itself. On an iPhone 16 its light is in the front camera 21 ms after
// it is handed over, against 37 ms for layers. It runs on a thread of its own, so a busy main thread costs no refresh.
//
// The glass is lit from the picture's memory as the scan comes to it, a refresh after the picture was due. So a picture
// is handed over with what is already up, and the new pattern is written into it just ahead of the scan: 20 ms later
// than it could be handed over. Only the processor may do that; iOS drops a picture the GPU touches after it was due.
//
// The scan takes a whole refresh from top to bottom, so in a mirror a new code need not be ready when it begins. Its lower
// lines are written, and the pattern chosen, just ahead of the scan where that is when a camera frame starts; the lines
// above still show the code before and follow at the next refresh. The examiner finds a code from six of its lines.
final class PatternPainter: NSObject, @unchecked Sendable {
    let layer = CAMetalLayer()
    // asked at every refresh, as late as still makes it: a new slot, if one starts then
    private var due: (@Sendable (Double) -> FastDrawing?)?
    // told after a slot has been handed over, with the milliseconds it took
    private var drawn: (@Sendable (FastDrawing, Double) -> Void)?

    // Painting starts this long before the deadline. Handed over 2 ms ahead a frame still made every refresh, and at
    // 1 ms none did; asking and painting take 1 ms, now and then 2.6.
    private static let ahead = 0.005
    // Writing into a picture that is handed over is due to start this long before its first line is lit, and starts up to
    // 1 ms late. On an iPhone 16 all of it was seen even when it started as that line was lit, and not 2 ms after.
    private static let lead = 0.0017
    // The new code's first line is lit this long before the camera's frame starts, and the frame still gathers light from
    // the six lines below it: of 1000 frames of a mirror the newest code was found in 96 % with a fifth of its light there.
    private static let settle = 0.001
    // Where a new code may begin: above, few squares tell codes apart; below, too few are left.
    static let firstLines = 9...15

    private struct Look {
        var size = CGSize.zero, scale: CGFloat = 1, insets = MirrorLayout.Insets()
        var qr = true, colour = true, codes = true
        var modules = 0, made = 0
    }
    private struct Fade {
        var from = SIMD3<Float>(repeating: 0), to = SIMD3<Float>(repeating: 0), began: Double?

        func colour(at t: Double) -> SIMD3<Float> {
            guard let began else { return from }
            return from + (to - from) * Float(min(1, max(0, (t - began) / PatternDisplay.fadeSeconds)))
        }
    }
    private let lock = NSLock()
    private var look = Look()
    private var thread: Thread?

    // held while any of these is touched: the pattern is written by another thread than hands the pictures over
    private let painting = NSLock()
    private let writer = DispatchQueue(label: "alethes.pattern.write", qos: .userInteractive)
    // pictures handed over that the scan has not come to yet, and which run they belong to
    private var waiting: [(picture: IOSurface, scan: Double, drawn: MTLCommandBuffer)] = [], run = 0
    private var scanned = 0.0
    // seconds from a scan's start to the start of the camera's next frame, where a camera keeps in step with the screen
    private var frameStart: (@Sendable () -> Double?)?
    private var texts: [String?] = [nil, nil]
    private var textures: [MTLTexture?] = [nil, nil]
    private var squares: [QRCode.Symbol?] = [nil, nil]
    private var fades = [Fade(), Fade()]

    private let queue: MTLCommandQueue, flat: MTLRenderPipelineState, symbol: MTLRenderPipelineState

    private static let source = """
    #include <metal_stdlib>
    using namespace metal;
    struct Corner { float4 at [[position]]; float2 uv; };
    vertex Corner corner(uint i [[vertex_id]], constant float4 &r [[buffer(0)]]) {
        float2 u = float2(i & 1, i >> 1);
        return { float4(r.xy + u * r.zw, 0, 1), u };
    }
    fragment float4 plain(Corner c [[stage_in]], constant float4 &colour [[buffer(0)]]) { return colour; }
    fragment float4 code(Corner c [[stage_in]], texture2d<float> t [[texture(0)]]) {
        constexpr sampler s(filter::nearest);
        if (t.sample(s, c.uv).r < 0.5) discard_fragment();
        return float4(0, 0, 0, 1);
    }
    """

    override init() { fatalError("use make()") }

    // nil where there is no Metal
    static func make() -> PatternPainter? {
        guard let d = MTLCreateSystemDefaultDevice(), let q = d.makeCommandQueue(), let lib = try? d.makeLibrary(source: source, options: nil) else { return nil }
        func pipeline(_ f: String) -> MTLRenderPipelineState? {
            let p = MTLRenderPipelineDescriptor()
            p.vertexFunction = lib.makeFunction(name: "corner")
            p.fragmentFunction = lib.makeFunction(name: f)
            p.colorAttachments[0].pixelFormat = .bgra8Unorm
            return try? d.makeRenderPipelineState(descriptor: p)
        }
        guard let a = pipeline("plain"), let b = pipeline("code") else { return nil }
        return PatternPainter(d, q, a, b)
    }

    private init(_ device: MTLDevice, _ q: MTLCommandQueue, _ a: MTLRenderPipelineState, _ b: MTLRenderPipelineState) {
        (queue, flat, symbol) = (q, a, b)
        super.init()
        layer.device = device
        layer.pixelFormat = .bgra8Unorm
        layer.colorspace = CGColorSpace(name: CGColorSpace.sRGB)
        layer.isOpaque = true
        // written into by hand
        layer.framebufferOnly = false
        // a third one would only wait in line
        layer.maximumDrawableCount = 2
        layer.actions = ["bounds": NSNull(), "position": NSNull(), "contents": NSNull(), "hidden": NSNull()]
        layer.isHidden = true
    }

    var modules: Int { lock.withLock { look.modules } }
    var symbolsMade: Int { lock.withLock { look.made } }
    var isRunning: Bool { thread != nil }

    @MainActor
    func resize(_ s: CGSize, scale: CGFloat, insets: MirrorLayout.Insets) {
        lock.withLock { (look.size, look.scale, look.insets) = (s, scale, insets) }
        layer.frame = CGRect(origin: .zero, size: s)
        layer.contentsScale = scale
        layer.drawableSize = CGSize(width: (s.width * scale).rounded(), height: (s.height * scale).rounded())
    }

    func setQRVisible(_ on: Bool) { lock.withLock { look.qr = on } }

    // Goes on from the colours the layers underneath show.
    @MainActor
    func start(upper: [UInt8], lower: [UInt8], modules: Int, colour: Bool, codes: Bool, due: @escaping @Sendable (Double) -> FastDrawing?, frameStart: @escaping @Sendable () -> Double?, drawn: @escaping @Sendable (FastDrawing, Double) -> Void) {
        stop()
        lock.withLock { (look.modules, look.colour, look.codes, look.made, look.qr) = (modules, colour, codes, 0, true) }
        painting.withLock {
            run += 1
            texts = [nil, nil]
            textures = [nil, nil]
            squares = [nil, nil]
            waiting = []
            scanned = 0
            self.frameStart = frameStart
            fades = [Fade(from: Self.vector(upper)), Fade(from: Self.vector(lower))]
            (self.due, self.drawn) = (due, drawn)
        }
        layer.isHidden = false
        #if os(iOS)
        let t = Thread { [self] in
            let link = CAMetalDisplayLink(metalLayer: layer)
            link.preferredFrameLatency = 1
            link.delegate = self
            link.add(to: .current, forMode: .default)
            while !Thread.current.isCancelled { RunLoop.current.run(mode: .default, before: Date(timeIntervalSinceNow: 0.05)) }
            link.invalidate()
        }
        t.name = "alethes.pattern"
        t.qualityOfService = .userInteractive
        thread = t
        t.start()
        #endif
    }

    // The last frame stays up until `hide`.
    @MainActor
    func stop() {
        thread?.cancel()
        thread = nil
        painting.withLock { run += 1 }
    }

    @MainActor
    func hide() {
        stop()
        layer.isHidden = true
    }

    // Takes on the slot that starts at `t`, if one does.
    private func step(_ t: Double) -> FastDrawing? {
        let slot = due?(t)
        let now = lock.withLock { look }
        if let d = slot {
            for (i, c) in [d.upperRGB, d.lowerRGB].enumerated() {
                let to = now.colour ? Self.vector(c) : SIMD3(repeating: 0)
                if fades[i].began == nil || fades[i].to != to { fades[i] = Fade(from: fades[i].colour(at: t), to: to, began: t) }
            }
            for (i, text) in (now.codes ? [d.upperQR, d.lowerQR] : [nil, nil]).enumerated() where text != texts[i] {
                texts[i] = text
                let s = text.flatMap { QRCode.symbol($0) }
                squares[i] = s
                textures[i] = s.flatMap(texture)
                if let s { lock.withLock { (look.modules, look.made) = (s.modules, look.made + 1) } }
            }
        }
        return slot
    }

    // What is up at `t`, slot or not: the colours may be on their way.
    private func draw(_ cmd: MTLCommandBuffer, into target: MTLTexture, at t: Double) {
        let now = lock.withLock { look }
        let l = MirrorLayout(size: now.size, scale: now.scale, modules: modules, insets: now.insets)
        draw(cmd, into: target, size: now.size, upper: fades[0].colour(at: t), lower: fades[1].colour(at: t), split: l.splitY, frames: l.frames, symbols: now.qr)
    }

    func paint(at t: Double, into target: MTLTexture, _ cmd: MTLCommandBuffer) -> FastDrawing? {
        painting.withLock {
            let slot = step(t)
            draw(cmd, into: target, at: t)
            return slot
        }
    }

    // The first row of a new pattern, and when the scan, which takes `sweep`, comes to it. The top without codes or a camera in step.
    static func firstRow(_ l: MirrorLayout, height: Double, sweep: Double, frameStart: Double?) -> (row: Int, after: Double) {
        guard let start = frameStart, let code = l.frames.first, height > 0 else { return (0, 0) }
        func line(_ m: Int) -> Double { code.minY + code.height * Double(m) / Double(l.modules) }
        let at = { (m: Int) in line(m) / height * sweep }
        // a frame that starts before it could see any is served by the pattern one refresh older, which is best the latest
        let m = firstLines.last { at($0) <= start - settle } ?? firstLines.last!
        return (Int((line(m) * l.scale).rounded()), at(m))
    }

    // The same by hand, row by row in the order the glass is lit, from `first` down.
    func write(_ f: IOSurface, at t: Double, from first: Int = 0) {
        let now = lock.withLock { look }, l = MirrorLayout(size: now.size, scale: now.scale, modules: modules, insets: now.insets)
        func pixel(_ c: SIMD3<Float>) -> UInt32 {
            let q = (c * 255).rounded(.toNearestOrAwayFromZero)
            return 0xff00_0000 | UInt32(q.x) << 16 | UInt32(q.y) << 8 | UInt32(q.z)
        }
        let w = f.width, h = f.height, halves = [pixel(fades[0].colour(at: t)), pixel(fades[1].colour(at: t))]
        let split = min(h, max(0, Int((l.splitY * now.scale).rounded())))
        // where rows change: the split, and every line of squares
        var bands: [(from: Int, half: Int, code: Int, line: Int)] = [(0, 0, -1, 0), (split, 1, -1, 0)]
        let px = l.frames.map { (x: Int(($0.minX * now.scale).rounded()), y: Int(($0.minY * now.scale).rounded()), side: Int(($0.width * now.scale).rounded())) }
        if now.qr {
            for (i, s) in squares.enumerated() {
                guard let s, i < px.count else { continue }
                for m in 0..<s.modules { bands.append((px[i].y + px[i].side * m / s.modules, i, i, m)) }
                bands.append((px[i].y + px[i].side, i, -1, 0))
            }
        }
        bands.sort { $0.from < $1.from }
        guard f.lock(options: [], seed: nil) == 0 else { return }
        defer { f.unlock(options: [], seed: nil) }
        var row = [UInt32](repeating: 0, count: w)
        for (k, b) in bands.enumerated() {
            let from = min(h, max(first, b.from)), to = k + 1 < bands.count ? min(h, bands[k + 1].from) : h
            guard from < to else { continue }
            row.withUnsafeMutableBufferPointer { r in
                r.update(repeating: halves[b.half])
                guard b.code >= 0, let s = squares[b.code] else { return }
                let p = px[b.code]
                for m in 0..<s.modules where s.isDark(m, b.line) {
                    let a = max(0, p.x + p.side * m / s.modules), z = min(w, p.x + p.side * (m + 1) / s.modules)
                    if a < z { r[a..<z].update(repeating: 0xff00_0000) }
                }
            }
            row.withUnsafeBytes { r in
                for y in from..<to { memcpy(f.baseAddress + y * f.bytesPerRow, r.baseAddress!, w * 4) }
            }
        }
    }

    // nil where the picture is not plain rows of pixels in shared memory
    private static func memory(_ t: MTLTexture) -> IOSurface? {
        guard t.storageMode == .shared, let r = t.iosurface else { return nil }
        let f = unsafeBitCast(r, to: IOSurface.self)
        return f.pixelFormat == 0x4247_5241 && f.planeCount == 0 && f.width == t.width && f.height == t.height && f.bytesPerRow >= t.width * 4 ? f : nil
    }

    private static func vector(_ c: [UInt8]) -> SIMD3<Float> { SIMD3(Float(c[0]), Float(c[1]), Float(c[2])) / 255 }

    // a new one each time: the last may still be on its way to the glass
    private func texture(_ s: QRCode.Symbol) -> MTLTexture? {
        let t = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .r8Unorm, width: s.modules, height: s.modules, mipmapped: false)
        t.usage = .shaderRead
        let made = queue.device.makeTexture(descriptor: t)
        s.dark.map { $0 ? UInt8(255) : 0 }.withUnsafeBytes { made?.replace(region: MTLRegionMake2D(0, 0, s.modules, s.modules), mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: s.modules) }
        return made
    }

    private func draw(_ cmd: MTLCommandBuffer, into target: MTLTexture, size: CGSize, upper: SIMD3<Float>, lower: SIMD3<Float>, split: CGFloat, frames: [CGRect], symbols: Bool) {
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = target
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].storeAction = .store
        pass.colorAttachments[0].clearColor = MTLClearColor(red: Double(lower.x), green: Double(lower.y), blue: Double(lower.z), alpha: 1)
        guard size.width > 0, let e = cmd.makeRenderCommandEncoder(descriptor: pass) else { return }
        func quad(_ r: CGRect) {
            var v = SIMD4<Float>(Float(r.minX / size.width * 2 - 1), Float(1 - r.minY / size.height * 2), Float(r.width / size.width * 2), Float(-r.height / size.height * 2))
            e.setVertexBytes(&v, length: 16, index: 0)
            e.drawPrimitives(type: .triangleStrip, vertexStart: 0, vertexCount: 4)
        }
        if upper != lower {
            var c = SIMD4<Float>(upper, 1)
            e.setRenderPipelineState(flat)
            e.setFragmentBytes(&c, length: 16, index: 0)
            quad(CGRect(x: 0, y: 0, width: size.width, height: split))
        }
        if symbols {
            e.setRenderPipelineState(symbol)
            for (t, r) in zip(textures, frames) {
                guard let t else { continue }
                e.setFragmentTexture(t, index: 0)
                quad(r)
            }
        }
        e.endEncoding()
    }

    // The frame for `t` once by hand and once by the GPU, for a check that they are the same: how many pixels differ.
    func differing(at t: Double) -> Int? {
        let w = Int(layer.drawableSize.width), h = Int(layer.drawableSize.height), d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: w, height: h, mipmapped: false)
        d.usage = .renderTarget
        d.storageMode = .shared
        guard let f = IOSurface(properties: [.width: w, .height: h, .bytesPerElement: 4, .pixelFormat: 0x4247_5241]),
              let target = queue.device.makeTexture(descriptor: d), let cmd = queue.makeCommandBuffer() else { return nil }
        painting.withLock {
            draw(cmd, into: target, at: t)
            write(f, at: t)
        }
        cmd.commit()
        cmd.waitUntilCompleted()
        var px = [UInt32](repeating: 0, count: w * h)
        target.getBytes(&px, bytesPerRow: w * 4, from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)
        return (0..<h).reduce(0) { n, y in
            let row = (f.baseAddress + y * f.bytesPerRow).assumingMemoryBound(to: UInt32.self)
            return n + (0..<w).reduce(0) { $0 + (px[y * w + $1] == row[$1] ? 0 : 1) }
        }
    }

    // The frame for `t` as a picture, for checks off screen.
    func picture(at t: Double, slot: @escaping @Sendable (Double) -> FastDrawing?) -> CGImage? {
        due = slot
        let w = Int(layer.drawableSize.width), h = Int(layer.drawableSize.height), d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: w, height: h, mipmapped: false)
        d.usage = .renderTarget
        d.storageMode = .shared
        guard w > 0, h > 0, let target = queue.device.makeTexture(descriptor: d), let cmd = queue.makeCommandBuffer() else { return nil }
        _ = paint(at: t, into: target, cmd)
        cmd.commit()
        cmd.waitUntilCompleted()
        var px = [UInt8](repeating: 0, count: w * h * 4)
        target.getBytes(&px, bytesPerRow: w * 4, from: MTLRegionMake2D(0, 0, w, h), mipmapLevel: 0)
        return px.withUnsafeMutableBytes { CGContext(data: $0.baseAddress, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue)?.makeImage() }
    }
}

#if os(iOS)
extension PatternPainter: CAMetalDisplayLinkDelegate {
    func metalDisplayLink(_ link: CAMetalDisplayLink, needsUpdate u: CAMetalDisplayLink.Update) {
        if let f = Self.memory(u.drawable.texture) { return handOver(u, f) }
        let wait = u.targetTimestamp - Self.ahead - CACurrentMediaTime()
        if wait > 0 { Thread.sleep(forTimeInterval: wait) }
        let began = CACurrentMediaTime()
        guard !Thread.current.isCancelled, let cmd = queue.makeCommandBuffer() else { return }
        let slot = paint(at: u.targetTimestamp, into: u.drawable.texture, cmd)
        cmd.present(u.drawable)
        cmd.commit()
        let took = (CACurrentMediaTime() - began) * 1000
        if let slot { drawn?(slot, took) }
    }

    // iOS takes the picture when this returns, so the wait for its scan is another thread's.
    private func handOver(_ u: CAMetalDisplayLink.Update, _ f: IOSurface) {
        guard !Thread.current.isCancelled, let cmd = queue.makeCommandBuffer() else { return }
        let scan = u.targetPresentationTimestamp
        nonisolated(unsafe) let picture = f
        let (mine, first) = painting.withLock {
            let gap = scan - scanned, sweep = gap > 0.007 && gap < 0.018 ? gap : u.targetPresentationTimestamp - u.targetTimestamp
            scanned = scan
            let now = lock.withLock { look }
            let l = MirrorLayout(size: now.size, scale: now.scale, modules: now.qr && now.codes ? now.modules : 0, insets: now.insets)
            draw(cmd, into: u.drawable.texture, at: scan - Self.lead)
            // on its way before the writer can come upon it here: it waits for the GPU to be done with these
            cmd.present(u.drawable)
            cmd.commit()
            waiting.append((f, scan, cmd))
            return (run, Self.firstRow(l, height: now.size.height, sweep: sweep, frameStart: frameStart?()))
        }
        let lit = scan + first.after, t = lit - Self.lead
        writer.async { [self] in
            let wait = t - CACurrentMediaTime()
            if wait > 0 { Thread.sleep(forTimeInterval: wait) }
            let began = CACurrentMediaTime()
            let slot: FastDrawing? = painting.withLock {
                // too late for this scan: the picture stays as it was handed over, and the slot waits for the next
                guard run == mine, began < lit else { return nil }
                let slot = step(t)
                write(picture, at: t, from: first.row)
                return slot
            }
            let took = (CACurrentMediaTime() - began) * 1000
            if let slot { drawn?(slot, took) }
            // the next ones were handed over with what was up before this; the GPU may still be at the last of them
            let later = painting.withLock {
                waiting.removeAll { $0.scan <= scan || $0.picture === picture }
                return run == mine ? waiting : []
            }
            for w in later {
                w.drawn.waitUntilCompleted()
                painting.withLock { if run == mine { write(w.picture, at: t) } }
            }
        }
    }
}
#endif
