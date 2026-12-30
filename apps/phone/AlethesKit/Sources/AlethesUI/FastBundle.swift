import AlethesCore
import Foundation

public struct FastCheck: Codable, Sendable, Equatable {
    public var name: String
    public var ok: Bool
    public var detail: String
}

// A run of slots no notary dated: first slot, last slot, length in ms where known.
public struct FastGap: Codable, Sendable, Equatable {
    public var from: UInt64
    public var to: UInt64
    public var ms: UInt64?
}

// What the app shows for a recording made under the block protocol.
public struct FastRecordingDetail: Codable, Sendable {
    public var sessionHex: String
    public var dateMs: UInt64
    public var durationMs: UInt64
    public var commits: Int
    // frames by camera: front, back
    public var frames: [Int]
    public var slots: Int
    public var closed: Bool
    // ended soon enough after the last picture that nothing can have followed
    public var whole: Bool
    public var ok: Bool
    public var failed: [String]
    public var checks: [FastCheck]
    // forgery window over the anchored slots, in ms
    public var windowMin: Int64?
    public var windowMedian: Int64?
    public var windowMax: Int64?
    public var gaps: [FastGap]
    public var notaries: [String]
    public var notaryURLs: [String: String]
    public var receipts: Int
    public var mode: UInt8
    public var emitters: UInt8
    public var slotMs: UInt32
    public var frameMs: UInt32
    public var trustNote: String?
    public var partNames: [String]
    public var partsVerified: Int
    public var partsMissing: Int
}

public enum FastBundle {
    // The block protocol's manifest opens with its version; the first protocol's has none.
    public static func isFast(_ dir: URL) -> Bool {
        guard let h = try? FileHandle(forReadingFrom: dir.appendingPathComponent("manifest.json")) else { return false }
        defer { try? h.close() }
        let head = String(decoding: (try? h.read(upToCount: 64)) ?? Data(), as: UTF8.self).filter { !$0.isWhitespace }
        return head.hasPrefix("{\"version\":2,")
    }

    public static func notaries(_ dir: URL) -> [FastNotary] {
        (try? Data(contentsOf: dir.appendingPathComponent(FastRecorder.sidecarName))).flatMap { try? JSONDecoder().decode([FastNotary].self, from: $0) } ?? []
    }

    private static func chain(_ m: Manifest) -> [Block] {
        let byId = Dictionary(m.blocks.map { ($0.id, $0.block) }, uniquingKeysWith: { $1 })
        var out = [Block]()
        var cur: Hash32? = m.head
        while let id = cur, out.count <= m.blocks.count, let b = byId[id] {
            out.append(b)
            cur = b.isKind(.open) ? nil : b.link(Rel.prev)
        }
        return out.reversed()
    }

    private struct Cached: Codable {
        var key: String
        var detail: FastRecordingDetail
    }

    // Kept beside the recordings, not inside one, so a bundle stays exactly what was recorded.
    static func cacheFile(_ dir: URL) -> URL {
        dir.deletingLastPathComponent().appendingPathComponent(".summaries").appendingPathComponent(dir.lastPathComponent + ".json")
    }

    public static func forget(_ dir: URL) {
        try? FileManager.default.removeItem(at: cacheFile(dir))
    }

    // Changes when the manifest, the notaries it is judged by, or the rules do.
    // Notaries the recording already names are left out: the app learns them a moment after it opens, and the answer is the same.
    static func cacheKey(_ dir: URL, _ extra: [String], _ minNotaries: Int, _ maxWindowMs: UInt64) -> String? {
        func stamp(_ name: String) -> String? {
            guard let a = try? FileManager.default.attributesOfItem(atPath: dir.appendingPathComponent(name).path), let size = a[.size] as? Int, let date = a[.modificationDate] as? Date else { return nil }
            return "\(size)@\(date.timeIntervalSince1970)"
        }
        guard let manifest = stamp("manifest.json") else { return nil }
        return ["5", manifest, stamp(FastRecorder.sidecarName) ?? "-", Set(extra).subtracting(notaries(dir).map(\.key)).sorted().joined(separator: ","), "\(minNotaries)", "\(maxWindowMs)"].joined(separator: "|")
    }

    // The same answer as `verify`, kept from the last time while nothing it rests on has changed:
    // verifying reads and hashes every part, which a list of recordings cannot afford on every look.
    public static func analyze(dir: URL, trusted extra: [String] = [], minNotaries: Int = 1, maxWindowMs: UInt64 = 5000, fresh: Bool = false) -> FastRecordingDetail? {
        let key = cacheKey(dir, extra, minNotaries, maxWindowMs)
        let file = cacheFile(dir)
        if !fresh, let key, let c = (try? Data(contentsOf: file)).flatMap({ try? JSONDecoder().decode(Cached.self, from: $0) }), c.key == key {
            return c.detail
        }
        guard let d = verify(dir: dir, trusted: extra, minNotaries: minNotaries, maxWindowMs: maxWindowMs) else { return nil }
        if let key, let data = try? JSONEncoder().encode(Cached(key: key, detail: d)) {
            try? FileManager.default.createDirectory(at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
            try? data.write(to: file, options: .atomic)
        }
        return d
    }

    public static func verify(dir: URL, trusted extra: [String] = [], minNotaries: Int = 1, maxWindowMs: UInt64 = 5000) -> FastRecordingDetail? {
        guard let m = try? Manifest(directory: dir) else { return nil }
        let side = notaries(dir)
        var keys = (side.map(\.key) + extra).compactMap { Hash32(hex: $0) }
        var trustNote: String?
        if keys.isEmpty {
            keys = m.blocks.map(\.block).filter { $0.isKind(.tick) }.map(\.author)
            trustNote = "No notary keys are configured for this recording; trusting the keys found inside it."
        }
        keys = Array(Set(keys)).sorted()
        var policy = Policy(trusted: keys, minNotaries: max(1, minNotaries))
        policy.maxWindowMs = maxWindowMs
        // as long as the examiner puts up with
        policy.maxGapMs = 2500
        let parts = dir.appendingPathComponent("parts")
        let r = Verifier.verify(m, policy: policy) { try? Data(contentsOf: parts.appendingPathComponent($0), options: .mappedIfSafe) }

        let blocks = chain(m)
        let open = blocks.first { $0.isKind(.open) }
        let commits = blocks.filter { $0.isKind(.commit) }
        let data = open?.openData
        let start = commits.compactMap(\.tStartMs).min() ?? open?.timeMs ?? 0
        // a hash is made some time after its film ends
        let end = (commits.filter { $0.link(Rel.video) != nil || $0.link(Rel.video2) != nil }.compactMap(\.tStartMs).max() ?? start) + UInt64(data?.segmentMs ?? 0)
        let windows = r.slots.compactMap(\.windowMs).sorted()
        let used = Set(m.blocks.map(\.block).filter { $0.isKind(.receipt) && keys.contains($0.author) }.map(\.author))
        return FastRecordingDetail(
            sessionHex: r.session.hex, dateMs: open?.timeMs ?? 0, durationMs: end >= start ? end - start : 0, commits: commits.count,
            frames: [commits.filter { $0.link(Rel.video) != nil }.count, commits.filter { $0.link(Rel.video2) != nil }.count],
            slots: r.slots.count, closed: blocks.last?.isKind(.close) ?? false, whole: r.closed, ok: r.ok, failed: r.failed,
            checks: r.checks.map { FastCheck(name: $0.name, ok: $0.ok, detail: $0.detail) },
            windowMin: windows.first, windowMedian: windows.isEmpty ? nil : windows[windows.count / 2], windowMax: windows.last,
            gaps: r.gaps.map { FastGap(from: $0.fromSlot, to: $0.toSlot, ms: $0.ms) },
            notaries: used.sorted().map(\.hex), notaryURLs: Dictionary(side.map { ($0.key, $0.url) }, uniquingKeysWith: { a, _ in a }),
            receipts: m.blocks.filter { $0.block.isKind(.receipt) }.count, mode: data?.mode ?? 0, emitters: data?.emitters ?? 0,
            slotMs: data?.slotMs ?? 0, frameMs: data?.segmentMs ?? 0, trustNote: trustNote,
            partNames: Set(m.files.values).sorted(), partsVerified: r.partsVerified, partsMissing: r.partsMissing)
    }

    // The recording as the graph view takes it: one hash per front camera frame. Commits that hold
    // only motion or the back camera are folded into the next frame's, which their chain binds as firmly.
    // When each frame's hash was really made, for recordings from before a hash said so itself: their
    // frame hashes claim the end of the film they cover. The back camera's hashes and the motion's
    // did not have to, so the time those took to be signed is taken off the frame's signature.
    static func hashTimes(_ commits: [(id: Hash32, block: Block)], receipts: [Block], told: [Hash32: Hash32], segment: UInt64) -> [Hash32: UInt64] {
        func capped(_ b: Block) -> Bool { b.tStartMs.map { b.timeMs >= $0 + segment && b.timeMs <= $0 + segment + 1 } ?? false }
        let frames = commits.filter { $0.block.link(Rel.video) != nil }, others = commits.filter { $0.block.link(Rel.video) == nil && !capped($0.block) }
        guard !others.isEmpty, frames.filter({ capped($0.block) }).count * 5 > frames.count * 4 else { return [:] }
        var signed = [Hash32: [Hash32: UInt64]]()
        for r in receipts { if let e = r.link(Rel.entry).flatMap({ told[$0] }) { signed[e, default: [:]][r.author] = r.timeMs } }
        var took = [Hash32: [UInt64]]()
        for c in others { for (n, at) in signed[c.id] ?? [:] where at >= c.block.timeMs { took[n, default: []].append(at - c.block.timeMs) } }
        let usual = took.mapValues { $0.sorted()[$0.count / 2] }
        return Dictionary(uniqueKeysWithValues: frames.map { f in
            let at = (signed[f.id] ?? [:]).compactMap { n, at in usual[n].map { at > $0 ? at - $0 : 0 } }.min() ?? 0
            return (f.id, max(f.block.timeMs, at))
        })
    }

    public static func graph(_ dir: URL) -> LoopGraph? {
        guard let m = try? Manifest(directory: dir) else { return nil }
        let blocks = Dictionary(m.blocks.map { ($0.id, $0.block) }, uniquingKeysWith: { a, _ in a }), told = m.told
        var mine = [(id: Hash32, block: Block)]()
        var cur: Hash32? = m.head
        while let id = cur, mine.count <= m.blocks.count, let b = blocks[id] {
            mine.append((id, b))
            cur = b.isKind(.open) ? nil : b.link(Rel.prev)
        }
        mine.reverse()
        guard let open = mine.first, open.block.isKind(.open) else { return nil }
        let sid = open.id, me = open.block.author
        let commits = mine.filter { $0.block.isKind(.commit) }
        let shown = commits.filter { $0.block.link(Rel.video) != nil }
        guard !shown.isEmpty else { return nil }
        let frames = Set(shown.map(\.id))
        // the frame commit a folded one leads into, and the last one at or before it
        var into = [Hash32: Hash32](), before = [Hash32: Hash32]()
        var edge: Hash32?
        for c in commits.reversed() {
            if frames.contains(c.id) { edge = c.id }
            into[c.id] = edge
        }
        edge = nil
        for c in commits {
            if frames.contains(c.id) { edge = c.id }
            before[c.id] = edge
        }
        let all = m.blocks.map { (id: $0.id, block: $0.block) }
        let ticks = all.filter { $0.block.isKind(.tick) }.sorted { $0.block.timeMs < $1.block.timeMs }
        var notaries = [Hash32]()
        for id in open.block.links(Rel.tick) {
            if let a = blocks[id]?.author, !notaries.contains(a) { notaries.append(a) }
        }
        for t in ticks where !notaries.contains(t.block.author) {
            notaries.append(t.block.author)
        }
        func name(_ key: Hash32) -> String {
            notaries.firstIndex(of: key).map { "Notary \(String(UnicodeScalar(UInt8(65 + min($0, 25)))))" } ?? "Notary"
        }
        let slots = all.filter { $0.block.isKind(.slot) && $0.block.author == me }.sorted { $0.block.seq < $1.block.seq }
        let patterns = Pattern.own(session: sid, slots: slots.map(\.block))
        let first = min(slots.first?.block.timeMs ?? .max, shown.first?.block.tStartMs ?? .max, shown.first?.block.timeMs ?? .max)
        let t0 = Double(first) - 100
        func t(_ ms: UInt64) -> Double { Double(ms) - t0 }

        var nodes = [LoopGraph.Node]()
        var edges = [(from: String, to: String)]()
        var have = Set<String>()
        func node(_ n: LoopGraph.Node) {
            if have.insert(n.id).inserted { nodes.append(n) }
        }
        func beacon(_ id: Hash32, seenAt ms: UInt64) {
            guard let b = blocks[id], let d = b.beaconData else { return }
            node(.init(id: id.hex, kind: .beacon, lane: "Public sources", t: t(ms), label: d.source, value: d.value.prefix(64).map { String(format: "%02x", $0) }.joined()))
        }
        node(.init(id: sid.hex, kind: .open, lane: "Session", t: t(open.block.timeMs), label: "open"))
        for tk in ticks {
            node(.init(id: tk.id.hex, kind: .tick, lane: name(tk.block.author), t: t(tk.block.timeMs), label: "\(tk.block.seq)", value: tk.block.tickData?.entropy.hex))
        }
        let segment = UInt64(open.block.openData?.segmentMs ?? 33)
        let made = hashTimes(commits, receipts: all.filter { $0.block.isKind(.receipt) }.map(\.block), told: told, segment: segment)
        for (k, c) in shown.enumerated() {
            let from = t(c.block.tStartMs ?? c.block.timeMs), to = k + 1 < shown.count ? t(shown[k + 1].block.tStartMs ?? c.block.timeMs) : from + Double(segment)
            node(.init(id: c.id.hex, kind: .commit, lane: "Session", t: t(made[c.id] ?? c.block.timeMs), label: "\(k)", film: from...max(from, to)))
        }
        // by notary and the entry signed
        var receipts = [[Hash32]: Hash32]()
        for r in all where r.block.isKind(.receipt) {
            guard let entry = r.block.link(Rel.entry).flatMap({ told[$0] }) else { continue }
            receipts[[r.block.author, entry]] = r.id
            guard frames.contains(entry) || entry == sid else { continue }
            node(.init(id: r.id.hex, kind: .receipt, lane: name(r.block.author), t: t(r.block.timeMs), label: "receipt"))
            edges.append((entry.hex, r.id.hex))
        }
        for (k, s) in slots.enumerated() {
            let own = "slot-\(s.block.seq)"
            let p = patterns[k]
            node(.init(id: own, kind: .slot, lane: "Pattern", t: t(s.block.timeMs), label: "\(s.block.seq)", rgb: p.upperRGB, rgb2: p.lowerRGB, colour: p.upperName == p.lowerName ? p.upperName : "\(p.upperName) and \(p.lowerName)"))
            for link in s.block.links {
                switch link.rel {
                case Rel.prev:
                    if let q = blocks[link.id], q.isKind(.slot) { edges.append(("slot-\(q.seq)", own)) }
                case Rel.tick:
                    if blocks[link.id] != nil { edges.append((link.id.hex, own)) }
                case Rel.receipt:
                    // a signature on a folded commit counts as one on the frame commit it follows
                    if let r = blocks[link.id], let entry = r.link(Rel.entry).flatMap({ told[$0] }), let frame = entry == sid ? sid : before[entry], let shownReceipt = receipts[[r.author, frame]] {
                        edges.append((shownReceipt.hex, own))
                    }
                case Rel.latest:
                    if let c = link.id == sid ? sid : before[link.id] { edges.append((c.hex, own)) }
                case Rel.beacon:
                    beacon(link.id, seenAt: s.block.timeMs)
                    if blocks[link.id] != nil { edges.append((link.id.hex, own)) }
                default:
                    break
                }
            }
        }
        for c in commits {
            guard let frame = into[c.id] else { continue }
            for q in c.block.links(Rel.slot) {
                if let b = blocks[q] { edges.append(("slot-\(b.seq)", frame.hex)) }
            }
        }
        for tk in ticks {
            for x in tk.block.links(Rel.beacon) where blocks[x] != nil {
                beacon(x, seenAt: tk.block.timeMs)
                edges.append((x.hex, tk.id.hex))
            }
        }
        let known = have
        var seen = Set<String>()
        edges = edges.filter { known.contains($0.from) && known.contains($0.to) && $0.from != $0.to && seen.insert($0.from + ">" + $0.to).inserted }
        let end = max(nodes.filter { $0.kind == .slot || $0.kind == .commit }.map(\.t).max() ?? 0, 1) + 100
        return LoopGraph(nodes: nodes, edges: edges, endMs: end, t0: t0)
    }

    // The session id and every part file, for sending the bundle somewhere.
    public static func files(_ dir: URL) -> (sessionHex: String, parts: [String])? {
        guard let m = try? Manifest(directory: dir), let open = chain(m).first, open.isKind(.open) else { return nil }
        return (open.id.hex, Set(m.files.values).sorted())
    }

    // Joins one camera's parts into a playable file next to the manifest, once.
    public static func assemble(_ dir: URL, second: Bool, name: String) -> URL? {
        let out = dir.appendingPathComponent(name)
        if FileManager.default.fileExists(atPath: out.path) { return out }
        guard let m = try? Manifest(directory: dir) else { return nil }
        let rels = second ? [Rel.init2, Rel.video2] : [Rel.`init`, Rel.video]
        let names = chain(m).filter { $0.isKind(.commit) }.flatMap { c in rels.compactMap { c.link($0) }.compactMap { m.files[$0.hex] } }
        guard names.count > 1 else { return nil }
        let tmp = dir.appendingPathComponent(name + ".part")
        FileManager.default.createFile(atPath: tmp.path, contents: nil)
        guard let h = try? FileHandle(forWritingTo: tmp) else { return nil }
        var buffer = Data()
        for n in names {
            guard let d = try? Data(contentsOf: dir.appendingPathComponent("parts/\(n)")) else { continue }
            buffer.append(d)
            if buffer.count > 4 << 20 {
                try? h.write(contentsOf: buffer)
                buffer.removeAll(keepingCapacity: true)
            }
        }
        try? h.write(contentsOf: buffer)
        try? h.close()
        return (try? FileManager.default.moveItem(at: tmp, to: out)) != nil ? out : nil
    }

    // Fetches what the notaries would be asked for later and keeps it with the recording, if it is not there yet.
    // Whether it is there now, however much of it.
    static func collect(_ dir: URL) async -> Bool {
        let asked = notaries(dir).compactMap { URL(string: $0.url) }.map { NotaryEndpoint(url: $0) }
        return asked.isEmpty ? false : (try? await Collect.add(to: dir, notaries: asked)) ?? false
    }

    // The checks that need the notaries' logs.
    public static func online(_ dir: URL, urls: [String]) async -> [FastCheck] {
        guard let m = try? Manifest(directory: dir) else { return [] }
        var known = [NotaryEndpoint]()
        var unreached = [String]()
        let used = Set(notaries(dir).map(\.url))
        for u in used.union(urls).sorted() {
            if let url = URL(string: u), let e = try? await NotaryEndpoint(url: url).withKey() { known.append(e) }
            else if used.contains(u) { unreached.append(u) }
        }
        guard !known.isEmpty else { return [FastCheck(name: "online.reached", ok: false, detail: "no notary of this recording is reachable")] }
        return await Online.checks(m, notaries: known, unreached: unreached).map { FastCheck(name: $0.name, ok: $0.ok, detail: $0.detail) }
    }
}
