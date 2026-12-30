import Foundation

// What a recording carries so that nobody has to be asked about it later: which notary received
// which hash, the place of every receipt in that notary's log, the stretch of log itself, and
// drand's signatures. Same rules and words as evidence.rs; drand's signatures are carried but only
// the Rust verifier checks them.
public struct Received: Equatable, Sendable {
    public var entry: Hash32
    public var notary: Hash32
    public var receipt: Hash32
    // number of the tick whose root covers the receipt
    public var tick: UInt64
    public var index: UInt32
    // from the leaf up
    public var path: [Hash32]
}

public struct Evidence: Sendable {
    // one receipt of each notary is shown for so many blocks of the chain; 1 for every receipt there is
    public var every: UInt32
    public var received: [Received]
    // beyond those in `blocks`: over the receipts that are shown, each notary's from the last one needed to where the
    // others linked it, and those that did. With `every` 1 each notary's ticks are one unbroken run
    public var ticks: [Signed]
    // by the beacon's id, hex
    public var beacons: [String: String]
}

public struct Carried: Equatable, Sendable {
    public var complete: Bool
    // as in the evidence; nil without any
    public var every: UInt32?
    // what would have to be asked for; says nothing against the recording
    public var missing: [String]
    var json: [String: Any] { ["complete": complete, "every": every.map { Int($0) as Any } ?? NSNull(), "missing": missing] }
}

// What a notary's log gave for one recording.
struct NotaryLog: Sendable {
    let notary: Hash32
    var ticks: [UInt64: Signed]
    var leaves: [UInt64: [Hash32]]
}

// Which receipts have to be shown in the notaries' logs. Because each block names the one before it, a receipt
// for one is a receipt for all up to it, so a few are enough. The ticks over the last block's receipts decide which:
// they come after everything they choose from, so the recorder cannot know them.
struct Draw {
    private struct Key: Hashable { let entry: Hash32, notary: Hash32 }
    // of so long a stretch of a recording at least one receipt is shown in each notary's log
    static let shownMs: UInt64 = 1000
    private var chain = [Signed]()
    private var ids = [Hash32]()
    // of two receipts for one block the first says when it was there
    private var receipts = [Key: (id: Hash32, block: Block)]()
    private let notaries: [Hash32]

    init(_ m: Manifest, _ notaries: [Hash32]) {
        self.notaries = Set(notaries).sorted()
        let byId = Dictionary(m.blocks.map { ($0.id, $0) }, uniquingKeysWith: { $1 })
        var next: Hash32? = m.head
        while let id = next {
            guard chain.count <= m.blocks.count, let s = byId[id], s.block.isKind(.open) || s.block.link(Rel.prev) != nil else {
                (chain, ids) = ([], [])
                break
            }
            chain.append(s)
            ids.append(id)
            next = s.block.isKind(.open) ? nil : s.block.link(Rel.prev)
        }
        chain.reverse()
        ids.reverse()
        let told = m.told
        for s in m.blocks where s.block.isKind(.receipt) {
            guard let entry = s.block.link(Rel.entry).flatMap({ told[$0] }) else { continue }
            let key = Key(entry: entry, notary: s.block.author), id = s.id
            if let first = receipts[key], (first.block.timeMs, first.id) <= (s.block.timeMs, id) { continue }
            receipts[key] = (id, s.block)
        }
    }

    private func receipt(_ i: Int, _ notary: Hash32) -> (id: Hash32, block: Block)? {
        ids.indices.contains(i) ? receipts[Key(entry: ids[i], notary: notary)] : nil
    }

    // The largest that shows a receipt for each `shownMs`, by the clock on which the recording was longest.
    var every: UInt32 {
        let took = notaries.compactMap { n -> UInt64? in
            let times = ids.indices.compactMap { receipt($0, n)?.block.timeMs }
            return times.max().map { $0 - times.min()! }
        }.max() ?? 0
        return UInt32(min(max(UInt64(ids.count) * Draw.shownMs / max(took, 1), 1), 1 << 20))
    }

    // The numbers of the ticks that decide, by notary.
    var deciding: [(notary: Hash32, tick: UInt64)] {
        notaries.compactMap { n in receipt(ids.count - 1, n).map { (n, Evidence.covering($0.block)) } }
    }

    // The receipts to show, given the ids of those ticks.
    func shown(_ every: UInt32, _ deciding: [Hash32]) -> [(id: Hash32, block: Block)] {
        let seed = DH("alethes/moments", deciding.sorted().flatMap(\.bytes))
        let every = Int(max(every, 1))
        var at = Set<Int>()
        for (k, from) in stride(from: 0, to: ids.count, by: every).enumerated() {
            let of = (from..<min(from + every, ids.count)).filter { chain[$0].block.isKind(.commit) && chain[$0].block.link(Rel.slot) != nil }
            if of.isEmpty { continue }
            let be = withUnsafeBytes(of: UInt64(k).bigEndian) { Array($0) }
            let drawn = H(seed.bytes + be).bytes.prefix(8).reduce(UInt64(0)) { $0 << 8 | UInt64($1) }
            at.insert(of[Int(drawn % UInt64(of.count))])
        }
        return notaries.flatMap { n in
            let signed = ids.indices.filter { receipt($0, n) != nil }
            // nothing later could stand in for the last one
            return at.union([signed.first, signed.last].compactMap { $0 }).sorted().compactMap { receipt($0, n) }
        }
    }
}

extension Evidence {
    // what a notary's clock may be set back by between a receipt and the next tick
    private static let clockStepMs: UInt64 = 100

    init(json any: Any?) throws {
        guard let d = any as? [String: Any], let list = d["received"] as? [Any], let ticks = d["ticks"] as? [Any] else { throw ProtoError("evidence is not readable") }
        if let n = d["every"] {
            guard let n = Wire.unsigned(n), let n = UInt32(exactly: n) else { throw ProtoError("every is not a number") }
            every = n
        } else {
            every = 1
        }
        received = try list.map { item in
            let o = try Wire.Object(item, fields: ["entry", "notary", "receipt", "tick", "index", "path"], "received")
            guard let path = o.d["path"] as? [String] else { throw ProtoError("path is not a list") }
            return Received(entry: try o.hash("entry"), notary: try o.hash("notary"), receipt: try o.hash("receipt"), tick: try o.int("tick"), index: try o.int("index"),
                            path: try path.map { h in try Hash32(hex: h) ?? { throw ProtoError("path is not made of hashes") }() })
        }
        self.ticks = try ticks.map(Wire.signed)
        if let b = d["beacons"], !(b is [String: String]) { throw ProtoError("beacons is not readable") }
        beacons = d["beacons"] as? [String: String] ?? [:]
    }

    func encode(to o: inout [UInt8]) {
        Wire.append("{\"every\":\(every),\"received\":[", to: &o)
        for (i, r) in received.enumerated() {
            let path = r.path.map { "\"\($0.hex)\"" }.joined(separator: ",")
            Wire.append("\(i > 0 ? "," : "")\n{\"entry\":\"\(r.entry.hex)\",\"notary\":\"\(r.notary.hex)\",\"receipt\":\"\(r.receipt.hex)\",\"tick\":\(r.tick),\"index\":\(r.index),\"path\":[\(path)]}", to: &o)
        }
        Wire.append("\n],\"ticks\":[", to: &o)
        for (i, t) in ticks.enumerated() {
            Wire.append(i > 0 ? ",\n" : "\n", to: &o)
            Wire.encode(t, to: &o)
        }
        Wire.append("\n],\"beacons\":{", to: &o)
        for (i, b) in beacons.sorted(by: { $0.key < $1.key }).enumerated() { Wire.append("\(i > 0 ? "," : "")\n\(Wire.quoted(b.key)):\(Wire.quoted(b.value))", to: &o) }
        Wire.append("}}", to: &o)
    }

    // The numbers of the ticks a recording needs of one notary: from the first it names to the one that covers its last receipt.
    static func span(_ m: Manifest, _ notary: Hash32) -> ClosedRange<UInt64>? {
        var lo = UInt64.max, hi = UInt64.min
        for b in m.blocks.lazy.map(\.block) where b.author == notary && (b.isKind(.tick) || b.isKind(.receipt)) {
            let seq = b.isKind(.tick) ? b.seq : covering(b)
            (lo, hi) = (min(lo, seq), max(hi, seq))
        }
        return lo <= hi ? lo...hi : nil
    }

    static func covering(_ receipt: Block) -> UInt64 { receipt.seq == .max ? .max : receipt.seq + 1 }

    // For `trusted`, of whom `logs` may show only some. `others` are ticks known from elsewhere: linked by some notary,
    // or carried before.
    static func gather(_ m: Manifest, trusted: [Hash32], _ logs: [NotaryLog], others: [Signed], beacons: [String: String], every: UInt32) -> Evidence {
        let all = every <= 1
        let byKey = Dictionary(logs.map { ($0.notary, $0) }, uniquingKeysWith: { a, _ in a })
        let needed = logs.map { span(m, $0.notary) }
        let carried = m.blocks.filter { $0.block.isKind(.tick) }
        var pool = [Hash32: Signed](), ofWhom = [Hash32: [(id: Hash32, tick: Signed)]]()
        for t in carried + logs.flatMap({ Array($0.ticks.values) }) + others {
            let id = t.id
            if pool.updateValue(t, forKey: id) == nil { ofWhom[t.block.author, default: []].append((id, t)) }
        }
        let shown: Set<Hash32>? = all ? nil : {
            let draw = Draw(m, trusted)
            let decided = draw.deciding.compactMap { d in ofWhom[d.notary]?.filter { $0.tick.block.seq == d.tick }.map(\.id).min() }
            return Set(draw.shown(every, decided).map(\.id))
        }()
        // each run goes on just far enough for every other notary to have linked it
        var ends = needed.map { $0?.upperBound ?? 0 }
        var linked = [Hash32]()
        for (of, l) in logs.enumerated() {
            guard let hi = needed[of]?.upperBound else { continue }
            let run = Dictionary(unbroken(l.ticks, from: hi).map { ($0.value.id, $0.seq) }, uniquingKeysWith: { a, _ in a })
            for by in logs where by.notary != l.notary {
                var near: (at: UInt64, seq: UInt64, id: Hash32)?, two: (seq: UInt64, ids: [Hash32])?
                for (id, t) in ofWhom[by.notary] ?? [] {
                    for to in t.block.links(Rel.tick) {
                        if let n = run[to] {
                            if near.map({ (n, t.block.seq, id) < ($0.at, $0.seq, $0.id) }) ?? true { near = (n, t.block.seq, id) }
                        } else if let other = pool[to]?.block, other.author == l.notary, let here = l.ticks[other.seq]?.id, here != to {
                            let found = [id, to, here]
                            if two.map({ t.block.seq < $0.seq || (t.block.seq == $0.seq && found.lexicographicallyPrecedes($0.ids)) }) ?? true { two = (t.block.seq, found) }
                        }
                    }
                }
                if let near {
                    ends[of] = max(ends[of], near.at)
                    linked.append(near.id)
                }
                // Any may have been shown another log. A tick of that and the one with its number here are proof of it.
                linked += two?.ids ?? []
            }
        }
        var seen = Set(carried.map(\.id))
        var ticks = [Signed]()
        for (i, l) in logs.enumerated() {
            guard let n = needed[i] else { continue }
            for (seq, t) in l.ticks.sorted(by: { $0.key < $1.key }) where seq >= (all ? n.lowerBound : n.upperBound) && seq <= ends[i] {
                if seen.insert(t.id).inserted { ticks.append(t) }
                if all { linked += t.block.links(Rel.tick) }
            }
        }
        for id in linked {
            guard let t = pool[id], seen.insert(id).inserted else { continue }
            ticks.append(t)
        }
        let received = m.blocks.filter { $0.block.isKind(.receipt) }.compactMap { r -> Received? in
            let id = r.id
            if let shown, !shown.contains(id) { return nil }
            let tick = Evidence.covering(r.block)
            guard let log = byKey[r.block.author] else { return nil }
            if let t = log.ticks[tick], seen.insert(t.id).inserted { ticks.append(t) }
            guard let leaves = log.leaves[tick], let entry = r.block.link(Rel.entry), let i = leaves.firstIndex(of: id) else { return nil }
            return Received(entry: entry, notary: r.block.author, receipt: id, tick: tick, index: UInt32(i), path: Merkle.proof(leaves, index: i))
        }
        return Evidence(every: max(every, 1), received: received, ticks: ticks, beacons: beacons)
    }

    // The ticks from this one on, for as long as there is one after another.
    static func unbroken<T>(_ ticks: [UInt64: T], from: UInt64) -> [(seq: UInt64, value: T)] {
        var out = [(seq: UInt64, value: T)](), seq = from
        while let t = ticks[seq] {
            out.append((seq, t))
            if seq == .max { break }
            seq += 1
        }
        return out
    }

    // Everything sound in either; the newer counts where both are. What is wrong is left out, so nothing is lost by
    // collecting again. A place under a tick that neither has stays, the older one first, unless there is a better one.
    static func merged(_ m: Manifest, _ new: Evidence, _ old: Evidence) -> Evidence {
        let sound = { (t: Signed) in t.block.isKind(.tick) && t.problem() == nil }
        var out = Evidence(every: new.every, received: [], ticks: [], beacons: [:])
        var ids = Set(m.blocks.map(\.id))
        out.ticks = (new.ticks + old.ticks).filter { sound($0) && ids.insert($0.id).inserted }
        let ticks = Dictionary(grouping: (m.blocks + out.ticks).filter(sound).map(\.block), by: { $0.author })
            .mapValues { Dictionary(grouping: $0, by: \.seq) }
        let receipts = Dictionary(m.blocks.filter { $0.block.isKind(.receipt) }.map { ($0.id, $0.block) }, uniquingKeysWith: { a, _ in a })
        // nil if there is no tick to tell by
        func right(_ r: Received) -> Bool? {
            guard let b = receipts[r.receipt], b.author == r.notary, b.link(Rel.entry) == r.entry, covering(b) == r.tick else { return false }
            guard let under = ticks[r.notary]?[r.tick] else { return nil }
            return under.compactMap(\.tickData).contains { Merkle.verify(id: r.receipt, index: Int(r.index), count: Int($0.count), path: r.path, root: $0.root) }
        }
        let places = (new.received + old.received).map { (place: $0, right: right($0)) }
        var placed = Set<Hash32>()
        for p in places.filter({ $0.right == true }) + places.filter({ $0.right == nil }).reversed() where placed.insert(p.place.receipt).inserted {
            out.received.append(p.place)
        }
        for b in m.blocks where b.block.beaconData != nil {
            let id = b.id.hex
            out.beacons[id] = [new.beacons[id], old.beacons[id]].compactMap { $0 }.first { signs($0, b.block) }
        }
        return out
    }

    // drand's value is the hash of its signature. The signature itself is checked by the Rust verifier only.
    static func signs(_ signature: String?, _ beacon: Block) -> Bool {
        guard let s = signature.flatMap(Hex.decode), let d = beacon.beaconData else { return false }
        return H(Data(s)) == Hash32(hex: Hex.encode(d.value))
    }

    private struct Found {
        var seen = 0
        var fails = [String]()
        func check(_ name: String) -> Check { Check(name: name, ok: fails.isEmpty, detail: fails.isEmpty ? "\(seen) checked" : fails.prefix(3).joined(separator: "; ")) }
    }

    // No checks without evidence.
    static func check(_ m: Manifest, trusted: [Hash32]) -> ([Check], Carried) {
        guard let e = m.evidence else { return ([], Carried(complete: false, every: nil, missing: ["the notaries' logs"])) }
        var chain = Found(), incl = Found(), links = Found(), missing = Set<String>()

        // two signed ticks with one number are proof against their notary, wherever they were found
        var known = [Hash32: Block](), byNotary = [Hash32: [UInt64: (id: Hash32, block: Block)]]()
        for t in m.blocks.filter({ $0.block.isKind(.tick) }) + e.ticks {
            let b = t.block
            guard b.isKind(.tick), t.problem() == nil else {
                chain.fails.append("tick \(b.seq) is not a valid tick")
                continue
            }
            let id = t.id
            known[id] = b
            if let other = byNotary[b.author]?[b.seq] {
                if other.id != id { links.fails.append("notary \(b.author.short) signed two ticks \(b.seq)") }
            } else {
                byNotary[b.author, default: [:]][b.seq] = (id, b)
            }
        }

        let keys = Set(trusted).sorted()
        let every = max(e.every, 1), all = every == 1
        var runs = [(key: Hash32, ticks: [UInt64: (id: Hash32, block: Block)], from: UInt64, needed: UInt64)]()
        for key in keys {
            let held = byNotary[key] ?? [:]
            var before: (seq: UInt64, id: Hash32, at: UInt64)?
            for (seq, t) in held.sorted(by: { $0.key < $1.key }) {
                if let p = before, t.block.timeMs < p.at || (p.seq + 1 == seq && t.block.link(Rel.prev) != p.id) { chain.fails.append("tick \(seq) of \(key.short) does not follow the one before") }
                before = (seq, t.id, t.block.timeMs)
                chain.seen += 1
            }
            guard let n = span(m, key) else { continue }
            // from the first tick needed on, or the last if not all are shown
            let from = all ? n.lowerBound : n.upperBound
            let run = Dictionary(uniqueKeysWithValues: unbroken(held, from: from).map { ($0.seq, $0.value) })
            if run[from] == nil || run[n.upperBound] == nil { missing.insert(all ? "ticks \(n.lowerBound) to \(n.upperBound) of \(key.short) in one run" : "tick \(n.upperBound) of \(key.short)") }
            runs.append((key, run, from, n.upperBound))
        }

        let shown: Set<Hash32>? = all ? nil : {
            let draw = Draw(m, keys)
            if every > draw.every { missing.insert("more receipts than one in \(every)") }
            return Set(draw.shown(every, draw.deciding.compactMap { byNotary[$0.notary]?[$0.tick]?.id }).map(\.id))
        }()
        var places = [Hash32: Received](), placed = Set<Hash32>()
        for r in e.received {
            if let other = places.updateValue(r, forKey: r.receipt), other != r { incl.fails.append("receipt \(r.receipt.short) is said to be in two places") }
        }
        for r in m.blocks where r.block.isKind(.receipt) {
            let b = r.block
            guard runs.contains(where: { $0.key == b.author }) else { continue }
            let id = r.id
            guard let at = places[id] else {
                if let shown, !shown.contains(id) { continue }
                missing.insert("the place of a receipt in the log of \(b.author.short)")
                continue
            }
            placed.insert(id)
            let covering = covering(b), covers = byNotary[b.author]?[covering]?.block
            if covers == nil { missing.insert("the tick over a receipt of \(b.author.short)") }
            guard at.tick == covering, at.notary == b.author, b.link(Rel.entry) == at.entry else {
                incl.fails.append("what is said of receipt \(id.short) is not what it says")
                continue
            }
            guard let covers, let tick = covers.tickData else { continue }
            if b.timeMs > covers.timeMs, b.timeMs - covers.timeMs > clockStepMs { incl.fails.append("receipt \(id.short) says it was given after the tick it is under") }
            incl.seen += 1
            if !Merkle.verify(id: id, index: Int(at.index), count: Int(tick.count), path: at.path, root: tick.root) {
                incl.fails.append("receipt \(id.short) is not under tick \(covering) of \(b.author.short)")
            }
        }
        // an entry for a notary that is not trusted here is nobody's claim; any other names a receipt that is not there
        if places.values.contains(where: { !placed.contains($0.receipt) && keys.contains($0.notary) }) { incl.fails.append("a hash is said to be received, without its receipt") }

        // Each notary's word for every other: a tick of it has to link one at or past the last one needed of the
        // other's, on the run shown. Without that a notary could be showing this recorder a log of its own.
        for by in runs {
            var reached = [Hash32: UInt64](), strange = 0
            for (seq, t) in byNotary[by.key] ?? [:] {
                for id in t.block.links(Rel.tick) {
                    if let b = known[id] {
                        if runs.first(where: { $0.key == b.author })?.ticks[b.seq]?.id == id { reached[b.author] = max(reached[b.author] ?? 0, b.seq) }
                    } else if all && seq >= by.from && seq <= by.needed {
                        strange += 1
                    }
                }
            }
            for of in runs where of.key != by.key {
                if let newest = reached[of.key], newest >= of.needed { links.seen += 1 } else { missing.insert("a tick in which \(by.key.short) links the last ones of \(of.key.short)") }
            }
            if strange > 0 { missing.insert("\(strange) ticks that \(by.key.short) links") }
        }
        let drand = "drand/52db9ba70e0cc0f6eaf7803dd07447a1f5477735fd3f661792ba94600c84e971"
        for b in m.blocks where b.block.beaconData?.source == drand && !signs(e.beacons[b.id.hex], b.block) { missing.insert("drand's signature for round \(b.block.seq)") }

        var out = [chain.check("evidence.ticks"), incl.check("evidence.inclusion")]
        if links.seen > 0 || !links.fails.isEmpty { out.append(links.check("evidence.links")) }
        // by their bytes, as Rust sorts
        return (out, Carried(complete: missing.isEmpty, every: every, missing: missing.sorted { $0.utf8.lexicographicallyPrecedes($1.utf8) }))
    }
}
