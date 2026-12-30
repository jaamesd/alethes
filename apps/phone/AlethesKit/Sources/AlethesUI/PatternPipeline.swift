import AlethesKit
import CoreGraphics
import Foundation

// One slot's pattern, drawn and ready to go on screen.
public struct ReadyPattern: @unchecked Sendable {
    public let slot: PendingSlot
    public let upper: QRCode.Symbol?
    public let lower: QRCode.Symbol?
    // one pixel per module: dark modules black, light ones clear
    public let upperImage: CGImage?
    public let lowerImage: CGImage?
    public let generationMs: Double
}

// Derives the next slot a moment before it is due and draws its symbols off the main thread,
// so the display refresh that shows it only swaps finished images. One slot is prepared at a time.
public final class PatternPipeline: @unchecked Sendable {
    public struct Stats: Sendable, Equatable {
        public var prepared = 0
        // refreshes at which a slot was due and its pattern was not ready
        public var notReady = 0
        public var totalMs = 0.0
        public var maxMs = 0.0
        public var meanMs: Double { prepared > 0 ? totalMs / Double(prepared) : 0 }
    }

    private let engine: SessionEngine
    private let drawQR: Bool
    private let queue = DispatchQueue(label: "dev.boreal.pattern", qos: .userInteractive)
    private let lock = Lock()
    private var ready: ReadyPattern?
    private var working = false
    private var counters = Stats()

    public init(engine: SessionEngine, drawQR: Bool) {
        self.engine = engine
        self.drawQR = drawQR
    }

    public var stats: Stats {
        lock.lock()
        defer { lock.unlock() }
        return counters
    }

    // Does nothing while a pattern is waiting or being made, so it can be called every refresh.
    public func prepare() {
        lock.lock()
        guard !working, ready == nil else {
            lock.unlock()
            return
        }
        working = true
        lock.unlock()
        queue.async { [self] in
            let t0 = DispatchTime.now().uptimeNanoseconds
            var made: ReadyPattern?
            // nil while no witness is live: the caller keeps the old pattern up and asks again
            if let p = try? engine.prepareSlot() {
                let pair = drawQR ? QRCode.pair(p.pattern.qr, p.pattern.qr2) : nil
                let ms = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
                made = ReadyPattern(slot: p, upper: pair?.upper, lower: pair?.lower, upperImage: pair?.upper.image, lowerImage: pair?.lower.image, generationMs: ms)
            }
            lock.lock()
            working = false
            ready = made
            if let made {
                counters.prepared += 1
                counters.totalMs += made.generationMs
                counters.maxMs = max(counters.maxMs, made.generationMs)
            }
            lock.unlock()
        }
    }

    // The prepared pattern, once: call when its slot is due, then tell the engine when it was shown.
    public func take() -> ReadyPattern? {
        lock.lock()
        defer { lock.unlock() }
        let r = ready
        ready = nil
        if r == nil {
            counters.notReady += 1
        }
        return r
    }
}
