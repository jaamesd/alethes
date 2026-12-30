#if os(iOS)
import AVFoundation
import QuartzCore
import UIKit

// Keeps both cameras in step with the screen. A frame that starts just as a new pattern has lit up rests on the
// newest one there is, and two cameras whose frames arrive together wait for each other. Left alone, both are luck and
// drift.
final class PhaseKeeper: NSObject, @unchecked Sendable {
    // Seconds from a refresh reaching the glass to the start of a frame, as measured on an iPhone 16.
    // The camera's clock is 1.4 ms a second slower than the screen's, so frames slide from here to 3 ms later and are then
    // put back. The painter begins each new code where the scan is when the frame starts; earlier than this there is
    // too little of a code above that place. The back camera keeps its distance from the front one.
    struct Wanted { var front = 0.007, back = 0.0164 }
    private struct Eye {
        var device: AVCaptureDevice?
        var pts = 0.0
        var slowed = false
        // rounds to sit out: a change takes a few frames to show
        var rest = 0
    }
    private let lock = NSLock(), queue: DispatchQueue, wanted: Wanted, period: Double
    private var eyes = [Eye(), Eye()], refresh = 0.0, link: CADisplayLink?, timer: DispatchSourceTimer?
    private static let every = 0.4
    // the most a frame is stretched: 58 frames a second at worst, for a moment
    private static let most = 0.0005

    init(front: AVCaptureDevice, back: AVCaptureDevice?, fps: Int, on queue: DispatchQueue, wanted: Wanted = Wanted()) {
        self.queue = queue
        self.wanted = wanted
        period = 1 / Double(fps)
        super.init()
        eyes[0].device = front
        eyes[1].device = back
    }

    func start() {
        DispatchQueue.main.async { [self] in
            // one frame to a refresh, or there is nothing to keep in step with
            guard abs(Double(UIScreen.main.maximumFramesPerSecond) * period - 1) < 0.01 else { return }
            let l = CADisplayLink(target: self, selector: #selector(tick(_:)))
            l.add(to: .main, forMode: .common)
            link = l
        }
        let t = DispatchSource.makeTimerSource(queue: queue)
        t.schedule(deadline: .now() + Self.every, repeating: Self.every)
        t.setEventHandler { [weak self] in self?.adjust() }
        t.resume()
        timer = t
    }

    func stop() {
        timer?.cancel()
        timer = nil
        DispatchQueue.main.async { [self] in
            link?.invalidate()
            link = nil
        }
    }

    @objc private func tick(_ l: CADisplayLink) { lock.withLock { refresh = l.targetTimestamp } }

    // Seconds from the last refresh to the start of a front frame; nil while nothing keeps them in step.
    var frameStart: Double? {
        lock.withLock { refresh > 0 && eyes[0].pts > 0 ? Self.wrap(eyes[0].pts - refresh, period) : nil }
    }

    func saw(_ camera: Int, _ pts: Double) { lock.withLock { eyes[camera].pts = pts } }

    private func adjust() {
        let (now, shown) = lock.withLock { (eyes, refresh) }
        guard shown > 0 else { return }
        for (n, want) in [wanted.front, wanted.back].enumerated() {
            guard let d = now[n].device, now[n].pts > 0 else { continue }
            let phase = Self.wrap(now[n].pts - shown, period)
            if now[n].rest > 0, !now[n].slowed {
                lock.withLock { eyes[n].rest -= 1 }
                continue
            }
            // Only waiting is possible. A little late or early is left alone, or this would hunt for ever.
            let wait = Self.wrap(want - phase, period), due = now[n].slowed || wait < 0.0015 || wait > period - 0.003 ? 0 : wait
            let stretch = due == 0 ? 0 : min(Self.most, due * 0.8 / (Self.every / period))
            guard stretch > 0 || now[n].slowed, (try? d.lockForConfiguration()) != nil else { continue }
            // rounded up: a rate the least bit over the format's own raises an exception
            let whole = CMTime(value: 1, timescale: CMTimeScale((1 / period).rounded())), t = stretch > 0 ? CMTime(value: CMTimeValue(((period + stretch) * 1_000_000).rounded(.up)), timescale: 1_000_000) : whole
            // the longer of the two first, whichever way it goes: the shortest may never exceed the longest
            if stretch > 0 { d.activeVideoMaxFrameDuration = t; d.activeVideoMinFrameDuration = t } else { d.activeVideoMinFrameDuration = t; d.activeVideoMaxFrameDuration = t }
            d.unlockForConfiguration()
            lock.withLock {
                eyes[n].slowed = stretch > 0
                eyes[n].rest = 1
            }
        }
    }

    private static func wrap(_ v: Double, _ p: Double) -> Double { let r = v.truncatingRemainder(dividingBy: p); return r < 0 ? r + p : r }
}
#endif
