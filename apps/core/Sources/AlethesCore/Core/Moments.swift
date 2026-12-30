import Foundation

public extension Verifier {
    // The forgery window at every frame of a camera, in ms: from the newest tick behind the pattern
    // on screen when the frame was taken, to the receipt of the commit that holds the frame, both on
    // one notary's clock. The slowest notary counts. A slot stays up past the commit that first links
    // it, so this is longer than the per-slot window, and it is what a forger really had.
    // Meaningful only for a bundle that verifies.
    static func momentWindows(_ m: Manifest, camera: Camera = .primary) -> [Int64] {
        let ticks = Dictionary(m.blocks.filter { $0.block.isKind(.tick) }.map { ($0.id, $0.block) }, uniquingKeysWith: { $1 })
        // of two receipts from one notary the first says when the hash was there
        var receipts = [Hash32: [Hash32: Block]]()
        let told = m.told
        for r in m.blocks.map(\.block) where r.isKind(.receipt) {
            if let e = r.link(Rel.entry).flatMap({ told[$0] }) {
                if let first = receipts[e]?[r.author], first.timeMs <= r.timeMs { continue }
                receipts[e, default: [:]][r.author] = r
            }
        }
        // a slot that links no tick still mixes the seed before it, and so the last tick behind that
        var behind = [Hash32: UInt64]()
        let slots = m.blocks.map(\.block).filter { $0.isKind(.slot) }.sorted { $0.seq < $1.seq }.map { s -> (at: UInt64, ticks: [Hash32: UInt64]) in
            for t in s.links(Rel.tick).compactMap({ ticks[$0] }) { behind[t.author] = max(behind[t.author] ?? 0, t.timeMs) }
            return (s.timeMs, behind)
        }
        var out = [Int64]()
        var i = -1
        for c in m.blocks.filter({ $0.block.isKind(.commit) && $0.block.link(camera.videoRel) != nil }).sorted(by: { $0.block.seq < $1.block.seq }) {
            guard let taken = c.block.tStartMs else { continue }
            while i + 1 < slots.count, slots[i + 1].at <= taken { i += 1 }
            guard i >= 0 else { continue }
            let w = (receipts[c.id] ?? [:]).values.compactMap { r in slots[i].ticks[r.author].map { Int64(r.timeMs) - Int64($0) } }.max()
            if let w { out.append(w) }
        }
        return out
    }
}
