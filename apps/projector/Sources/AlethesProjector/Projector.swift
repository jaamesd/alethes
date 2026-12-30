import AppKit
import AlethesCore
import Metal
import QuartzCore

// Fills one display with pictures, pixel for pixel, and says when each refresh reaches it.
final class Projector: NSObject, @unchecked Sendable {
    let screen: NSScreen
    let hz: Double
    private let window: NSWindow
    private let layer = CAMetalLayer()
    private let device: MTLDevice
    private let commands: MTLCommandQueue
    private let pipeline: MTLRenderPipelineState
    private var link: CADisplayLink?
    private var thread: Thread?
    private let lock = NSLock()
    private var onRefresh: (@Sendable (Double) -> Picture?)?
    private var due: Picture?
    private var still: Picture?
    private var refreshes = 0
    private(set) var failed = 0
    @MainActor private var over = false
    // How a picture is sent. Synced, macOS holds each one back a whole refresh; unsynced and sent just before the refresh it is for,
    // it is on in time. Chosen that late, it also carries fresher randomness. The other ways are for the lab to compare.
    // `alone`: nothing is sent while the last picture has not appeared. At a picture every refresh one late one would otherwise
    // hold up all after it, and macOS keeps such a queue for good: a refresh or two of delay.
    struct Way: Sendable { var atOnce = true, lead = 0.001, buffers = 3, synced = false, alone = true }
    private var waiting = 0.0
    private(set) var skipped = 0
    private let way: Way
    // when a picture was asked for, sent, and by the system's word on show
    var presented: (@Sendable (Double, Double, Double) -> Void)?

    // `pixels` are BGRA, shown without smoothing over the whole display
    struct Picture: Sendable {
        let width: Int, height: Int
        let pixels: [UInt32]
        static func plain(_ grey: UInt8) -> Picture { Picture(width: 1, height: 1, pixels: [0xFF00_0000 | UInt32(grey) << 16 | UInt32(grey) << 8 | UInt32(grey)]) }
    }

    // displays that could be a projector, the likeliest first: not the main one, 1080 lines
    @MainActor static func candidates() -> [NSScreen] {
        func cost(_ s: NSScreen) -> Int {
            let w = Int(s.frame.width * s.backingScaleFactor), h = Int(s.frame.height * s.backingScaleFactor)
            return (w == 1920 && h == 1080 ? 0 : 10) + (CGDisplayIsBuiltin(s.number) != 0 ? 20 : 0)
        }
        return NSScreen.screens.dropFirst().map { (cost($0), $0) }.sorted { $0.0 < $1.0 }.map(\.1)
    }

    @MainActor init(_ screen: NSScreen, corner: Bool = false, way: Way = Way()) throws {
        self.screen = screen
        self.way = way
        hz = Double(max(screen.maximumFramesPerSecond, 24))
        guard let d = MTLCreateSystemDefaultDevice(), let q = d.makeCommandQueue() else { throw ProtoError("no graphics device") }
        device = d
        commands = q
        let source = """
        #include <metal_stdlib>
        using namespace metal;
        struct V { float4 at [[position]]; float2 uv; };
        vertex V corner(uint i [[vertex_id]]) { float2 p = float2(i << 1 & 2, i & 2); return { float4(p * float2(2, -2) + float2(-1, 1), 0, 1), p }; }
        fragment float4 dot_(V v [[stage_in]], texture2d<float> t [[texture(0)]]) { constexpr sampler s(filter::nearest); return t.sample(s, v.uv); }
        """
        let lib = try d.makeLibrary(source: source, options: nil)
        let p = MTLRenderPipelineDescriptor()
        p.vertexFunction = lib.makeFunction(name: "corner")
        p.fragmentFunction = lib.makeFunction(name: "dot_")
        p.colorAttachments[0].pixelFormat = .bgra8Unorm
        pipeline = try d.makeRenderPipelineState(descriptor: p)
        window = NSWindow(contentRect: screen.frame, styleMask: .borderless, backing: .buffered, defer: false)
        super.init()
        layer.device = d
        layer.pixelFormat = .bgra8Unorm
        layer.framebufferOnly = true
        layer.displaySyncEnabled = way.synced
        layer.maximumDrawableCount = way.buffers
        layer.isOpaque = true
        layer.contentsScale = screen.backingScaleFactor
        layer.drawableSize = CGSize(width: screen.frame.width * screen.backingScaleFactor, height: screen.frame.height * screen.backingScaleFactor)
        let view = NSView(frame: CGRect(origin: .zero, size: screen.frame.size))
        view.wantsLayer = true
        view.layer = layer
        window.contentView = view
        window.setFrame(corner ? CGRect(origin: screen.frame.origin, size: CGSize(width: 2, height: 2)) : screen.frame, display: true)
        window.level = .screenSaver
        window.backgroundColor = .black
        window.isReleasedWhenClosed = false
        window.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary]
        window.ignoresMouseEvents = true
        window.orderFrontRegardless()
        overLock()
        // its own thread: a busy interface must not hold up the light
        let l = view.displayLink(target: self, selector: #selector(refresh(_:)))
        l.preferredFrameRateRange = CAFrameRateRange(minimum: Float(hz), maximum: Float(hz), preferred: Float(hz))
        link = l
        let t = Thread {
            l.add(to: .current, forMode: .default)
            while !Thread.current.isCancelled { RunLoop.current.run(mode: .default, before: Date(timeIntervalSinceNow: 0.2)) }
        }
        t.qualityOfService = .userInteractive
        t.start()
        thread = t
        show(.plain(0))
    }

    // In front of the lock screen when there is one, on this display alone.
    @MainActor func overLock() {
        if !over, isLocked() { over = showOverLock(window) }
    }

    @MainActor func close() {
        link?.invalidate()
        thread?.cancel()
        window.orderOut(nil)
    }

    // Until told otherwise, one picture.
    func show(_ p: Picture) { lock.withLock { (onRefresh, due, still) = (nil, p, p) } }

    // Asked at every refresh, with the time it reaches the display; nil leaves the picture alone.
    func drive(_ f: @escaping @Sendable (Double) -> Picture?) { lock.withLock { (onRefresh, still) = (f, nil) } }

    // A display that is only just waking takes no picture, or takes it and shows nothing: what failed is tried again
    // at the next refresh, and a still picture is sent again a few times a second.
    @objc private func refresh(_ l: CADisplayLink) {
        if way.lead > 0 {
            let wait = l.targetTimestamp - way.lead - CACurrentMediaTime()
            if wait > 0, wait < 0.05 { Thread.sleep(forTimeInterval: wait) }
        }
        // a picture whose appearance is never reported, as while a display wakes, holds up nothing for long
        let held = lock.withLock { () -> Bool in
            let h = way.alone && waiting > 0 && CACurrentMediaTime() - waiting < 0.1
            skipped += h ? 1 : 0
            return h
        }
        if held { return }
        let f = lock.withLock { onRefresh }
        let new = f?(l.targetTimestamp)
        let p = lock.withLock { () -> Picture? in
            if let new { due = new }
            if due == nil, onRefresh == nil, let still, refreshes % 15 == 0 { due = still }
            refreshes += 1
            return due
        }
        guard let p else { return }
        let drawn = draw(p, at: l.targetTimestamp)
        lock.withLock { if drawn { due = nil } else { failed += 1 } }
    }

    private func draw(_ p: Picture, at time: Double) -> Bool {
        guard let drawable = layer.nextDrawable(), let b = commands.makeCommandBuffer(), encode(p, into: drawable.texture, b) else { return false }
        let sent = CACurrentMediaTime()
        lock.withLock { waiting = sent }
        drawable.addPresentedHandler { [weak self] d in
            self?.lock.withLock { if self?.waiting == sent { self?.waiting = 0 } }
            self?.presented?(time, sent, d.presentedTime)
        }
        if way.atOnce { b.present(drawable) } else { b.present(drawable, atTime: time) }
        b.commit()
        return true
    }

    private func encode(_ p: Picture, into target: MTLTexture, _ b: MTLCommandBuffer) -> Bool {
        let t = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: p.width, height: p.height, mipmapped: false)
        guard let texture = device.makeTexture(descriptor: t) else { return false }
        p.pixels.withUnsafeBytes { texture.replace(region: MTLRegionMake2D(0, 0, p.width, p.height), mipmapLevel: 0, withBytes: $0.baseAddress!, bytesPerRow: p.width * 4) }
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = target
        pass.colorAttachments[0].loadAction = .dontCare
        guard let e = b.makeRenderCommandEncoder(descriptor: pass) else { return false }
        e.setRenderPipelineState(pipeline)
        e.setFragmentTexture(texture, index: 0)
        e.drawPrimitives(type: .triangle, vertexStart: 0, vertexCount: 3)
        e.endEncoding()
        return true
    }

    // The pixels a display of this size would get.
    func rendered(_ p: Picture, width: Int, height: Int) -> [UInt32] {
        let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .bgra8Unorm, width: width, height: height, mipmapped: false)
        d.usage = .renderTarget
        guard let t = device.makeTexture(descriptor: d), let b = commands.makeCommandBuffer(), encode(p, into: t, b) else { return [] }
        b.commit()
        b.waitUntilCompleted()
        var out = [UInt32](repeating: 0, count: width * height)
        out.withUnsafeMutableBytes { t.getBytes($0.baseAddress!, bytesPerRow: width * 4, from: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0) }
        return out
    }
}

extension NSScreen {
    var number: CGDirectDisplayID { deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? CGDirectDisplayID ?? 0 }
}
