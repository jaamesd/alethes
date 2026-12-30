import AlethesCore
import CoreVideo
import Foundation

// Keeps each camera's gain where most of the pattern can be read, from the very frames that are recorded: nothing has to be shown or waited for.
// It looks a few times a second on a queue of its own.
final class LightKeeper: @unchecked Sendable {
    static let gains = [0, 5, 10, 15, 20, 30, 40]
    private let feed: CameraFeed
    private let work: DispatchQueue
    private let lock = NSLock()
    private var id: Int?
    private var last = 0.0, busy = false
    // confined to `work`
    private var low: [UInt8] = [], high: [UInt8] = [], seen = 0, calm = 0.0

    init(_ feed: CameraFeed) {
        self.feed = feed
        work = DispatchQueue(label: "alethes.rig.light.\(feed.device.uniqueID)", qos: .utility)
        id = feed.add { [weak self] image, pts in self?.take(image, pts) }
    }

    func stop() { if let id { feed.remove(id) } }

    private func take(_ image: CVPixelBuffer, _ pts: Double) {
        guard lock.withLock({ () -> Bool in
            guard !busy, pts - last > 0.045 else { return false }
            (busy, last) = (true, pts)
            return true
        }) else { return }
        nonisolated(unsafe) let image = image
        work.async { [self] in
            look(sparse(image), pts)
            lock.withLock { busy = false }
        }
    }

    // every 24th pixel of every 24th row
    private func sparse(_ p: CVPixelBuffer) -> [UInt8] {
        CVPixelBufferLockBaseAddress(p, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(p, .readOnly) }
        let w = CVPixelBufferGetWidthOfPlane(p, 0), h = CVPixelBufferGetHeightOfPlane(p, 0), row = CVPixelBufferGetBytesPerRowOfPlane(p, 0)
        guard let b = CVPixelBufferGetBaseAddressOfPlane(p, 0)?.assumingMemoryBound(to: UInt8.self) else { return [] }
        return stride(from: 0, to: h, by: 24).flatMap { y in stride(from: 0, to: w, by: 24).map { b[y * row + $0] } }
    }

    // Every cell is lit in half of the patterns, so over a few of them the brightest a pixel was is how it looks lit.
    private func look(_ y: [UInt8], _ pts: Double) {
        guard pts > calm, !y.isEmpty else { return }
        if low.count != y.count { (low, high, seen) = (y, y, 0) }
        for i in y.indices { (low[i], high[i]) = (min(low[i], y[i]), max(high[i], y[i])) }
        seen += 1
        guard seen >= 8 else { return }
        let lit = zip(low, high).filter { $1 > $0 &+ 8 || $1 > 230 }.map(\.1).sorted()
        let top = high.sorted()[high.count * 98 / 100]
        (low, high, seen) = ([], [], 0)
        // so dark that no pattern shows: up, or it stays that way
        guard lit.count > 60 || top < 60 else { return }
        guard lit.count > 60 else { return step(1, pts) }
        let burnt = Double(lit.count - (lit.firstIndex { $0 > 228 } ?? lit.count)) / Double(lit.count), middle = lit[lit.count / 2]
        step(burnt > 0.12 || middle > 200 ? -1 : middle < 55 && burnt < 0.02 ? 1 : 0, pts)
    }

    private func step(_ by: Int, _ pts: Double) {
        let to = Self.gains.enumerated().min { abs($0.element - feed.gainNow) < abs($1.element - feed.gainNow) }!.offset + by
        guard by != 0, Self.gains.indices.contains(to) else { return }
        feed.setGain(Self.gains[to])
        // frames taken with the old gain are still on their way
        calm = pts + 0.25
    }
}
