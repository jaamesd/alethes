import Foundation

public struct Policy: Sendable {
    public var trusted: [Hash32]
    public var minNotaries = 1
    public var maxWindowMs: UInt64 = 5000
    // how old, by its notary's clock, a receipt mixed into a slot may be
    public var maxReceiptAgeMs: UInt64 = 1000
    public var minSlotMs = Proto.minSlotMs
    public var minSegmentMs = Proto.minSegmentMs
    // longest stretch of slots no notary anchors that still passes; 0 accepts none
    public var maxGapMs: UInt64 = 0

    public init(trusted: [Hash32], minNotaries: Int = 1) {
        self.trusted = trusted
        self.minNotaries = minNotaries
    }
}

public struct Check: Equatable, Sendable {
    public let name: String
    public let ok: Bool
    public let detail: String
}

public struct PartReport: Sendable {
    public let rel: String
    public let id: Hash32
    public let len: UInt64
    // bundle-relative, from `manifest.files`
    public let file: String?
}

public struct SegmentReport: Sendable {
    public let index: UInt64
    public let commit: Hash32
    public let slots: Int
    public let notaries: Int
    public let recvTimeMs: UInt64?
    public let windowMsMin: Int64?
    public let windowMsMax: Int64?
    public let receiptAgeMsMax: UInt64?
    public let parts: [PartReport]
}

public struct SlotReport: Sendable {
    public let index: UInt64
    public let epoch: UInt64
    public let epoch2: UInt64
    public let commitIndex: UInt64
    public let tMs: UInt64
    public let shown: Pattern
    public let tickTimeMs: UInt64?
    public let windowMs: Int64?
    // with `Proto.emitSteady`, the text this slot puts on the lower symbol, if it changes that one
    public var lowerText: String?
    // false where enough notaries did not bound when this pattern was made
    public var anchored = true
}

// A run of slots that are not anchored: order and continuity hold, timing does not.
public struct GapReport: Equatable, Sendable {
    public let fromSlot: UInt64
    public let toSlot: UInt64
    // from the last tick before to the first receipt after, as enough notaries saw it
    public let ms: UInt64?
}

// One thing the person was asked to do, from the slot that first asked for it.
public struct ActionReport: Sendable {
    public let slot: UInt64
    public let tMs: UInt64
    public let index: Int
    public var name: String { Pattern.actions[index] }
}

public struct Report: Sendable {
    public var ok: Bool
    public let session: Hash32
    public let sessionKey: Hash32
    public let mode: UInt8
    public let emitters: UInt8
    public let notaries: [Hash32]
    public var checks: [Check]
    public let segments: [SegmentReport]
    public let slots: [SlotReport]
    public let gaps: [GapReport]
    // what the person was asked to do, if prompts were on
    public let actions: [ActionReport]
    public let partsVerified: Int
    public let partsMissing: Int
    // Whether capture.json is the one the recorder committed to: "signed", "changed", or "unsigned" if it committed to
    // none that is here. Nil without that file.
    public let capture: String?
    // The session was closed right after its last commit. If not, what is here holds, but more may have
    // followed it: an end cut off can be replaced by a close made later.
    public let closed: Bool
    // whether the recording itself holds all there is to check, or who else would have to be asked
    public let evidence: Carried

    public var failed: [String] { checks.filter { !$0.ok }.map(\.name) }

    public mutating func add(_ more: [Check]) {
        checks += more
        ok = checks.allSatisfy(\.ok)
    }
}

struct Acc {
    // a failure tagged with slots is one of liveness there, which an accepted gap covers
    var fails: [(why: String, slots: [UInt64])] = []
    var leads: [(why: String, slots: [UInt64])] = []
    var seen = 0

    mutating func fail(_ m: String) { fails.append((m, [])) }
    // the verdict that explains the others is reported first
    mutating func lead(_ m: String) { leads.append((m, [])) }
    mutating func soft(_ slots: [UInt64], _ m: String) { fails.append((m, slots)) }

    func done(_ name: String, past accepted: [UInt64: UInt64] = [:]) -> Check {
        let left = (leads.reversed() + fails).filter { !$0.slots.contains { accepted[$0] != nil } }
        if left.isEmpty { return Check(name: name, ok: true, detail: "\(seen) checked") }
        let more = left.count - 3
        return Check(name: name, ok: false, detail: left.prefix(3).map(\.why).joined(separator: "; ") + (more > 0 ? "; and \(more) more" : ""))
    }
}

// How much later `a` is than `b`, for any two times somebody may claim.
func apart(_ a: UInt64, _ b: UInt64) -> Int64 {
    a >= b ? Int64(clamping: a - b) : b - a > UInt64(Int64.max) ? .min : -Int64(b - a)
}

func plus(_ a: UInt64, _ b: UInt64) -> UInt64 {
    let (sum, over) = a.addingReportingOverflow(b)
    return over ? .max : sum
}

// Same checks, names, order and wording as `alethes_core::verify`, so reports can be compared.
public enum Verifier {
    private struct Segment {
        let id: Hash32
        let block: Block
        let index: UInt64
        // ascending slot number: the links themselves are in id order
        let slots: [Block]
    }

    public static func verify(directory: URL, policy: Policy) throws -> Report {
        let parts = directory.appendingPathComponent("parts")
        return verify(try Manifest(directory: directory), policy: policy) { try? Data(contentsOf: parts.appendingPathComponent($0)) }
    }

    // capture.json lies beside the parts and `files` cannot name it, so `read` is asked for it by this.
    private static let captureFile = "../capture.json"
    // What the `info` part that holds a copy of it starts with.
    static let capturePart = Data("CAP1".utf8)

    // The session's chain and everything its blocks and the notaries' lead to. A notary's own block needs nothing that
    // leads to it, since it is signed: a recorder keeps a few more ticks than it used.
    private static func belonging(_ chain: [Hash32], _ all: [Hash32: Block]) -> Set<Hash32> {
        var next = chain + all.filter { $0.value.isKind(.tick) || $0.value.isKind(.receipt) }.map(\.key)
        var found = Set<Hash32>()
        while let id = next.popLast() {
            guard let b = all[id], found.insert(id).inserted else { continue }
            // a receipt for something else does not make that a part of this
            for l in b.links where l.rel < Rel.raw && l.rel != Rel.entry { next.append(l.id) }
        }
        return found
    }

    // `read` returns the bytes of a file named in `manifest.files`, if supplied.
    public static func verify(_ m: Manifest, policy p: Policy, read: (String) -> Data?) -> Report {
        let trusted = Set(p.trusted)
        var checks = [Check]()

        // every block is looked up by its recomputed id; `problems` holds the ones that are not valid
        let listed = m.blocks.map { (id: $0.id, block: $0.block) }
        let all = Dictionary(listed.map { ($0.id, $0.block) }, uniquingKeysWith: { $1 })
        let head = all[m.head]
        let sid = head.map { $0.isKind(.open) ? m.head : $0.link(Rel.session) ?? .zero } ?? .zero
        let open = all[sid].flatMap { $0.isKind(.open) ? $0 : nil }
        let od = open?.openData
        let pk = open?.author ?? .zero
        let version = od?.version ?? Proto.oldestSession
        var problems = [Hash32: String]()
        for s in m.blocks { if let why = s.problem(sessionVersion: version) { problems[s.id] = why } }
        // what a receipt names as its entry leads to the block that was meant, and to no block if none here was told that way
        let meant = Dictionary(listed.filter(\.block.isSessionKind).map { ($0.block.told(version, id: $0.id), $0.id) }, uniquingKeysWith: { $1 })
        func entry(of receipt: Block) -> Hash32? { receipt.link(Rel.entry).map { meant[$0] ?? .zero } }

        var a = Acc()
        a.seen = 1
        if m.version != Proto.version { a.fail("unsupported bundle version") }
        if let o = od {
            if let why = problems[sid] { a.fail("open block: \(why)") }
            if !(Proto.oldestSession...Proto.sessionVersion).contains(o.version) { a.fail("unsupported version") }
            // a policy can ask for slower slots, never for faster than the protocol allows
            let slotFloor = max(p.minSlotMs, Proto.minSlotMs)
            if o.slotMs < slotFloor { a.fail("slot_ms \(o.slotMs) is below the minimum \(slotFloor)") }
            let segmentFloor = max(p.minSegmentMs, Proto.minSegmentMs)
            if o.segmentMs < segmentFloor { a.fail("segment_ms \(o.segmentMs) is below the minimum \(segmentFloor)") }
            if o.mode > Proto.modeProjected { a.fail("unknown mode \(o.mode)") }
        } else {
            a.fail("head does not lead to an open block in the bundle")
        }
        checks.append(a.done("open"))

        a = Acc()
        if trusted.isEmpty { a.fail("no trusted notaries configured") }
        var tickById = [Hash32: Block]()
        var beaconById = [Hash32: BeaconData]()
        for (id, b) in listed {
            if b.isKind(.tick) {
                a.seen += 1
                if !trusted.contains(b.author) {
                    a.fail("tick \(b.seq) is from untrusted notary \(b.author.short)")
                } else if let why = problems[id] {
                    a.fail("tick \(b.seq): \(why)")
                } else {
                    tickById[id] = b
                }
            } else if b.isKind(.beacon) {
                a.seen += 1
                if problems[id] == nil, let d = b.beaconData {
                    beaconById[id] = d
                } else {
                    a.fail("beacon \(b.seq): \(problems[id] ?? "malformed")")
                }
            }
        }
        checks.append(a.done("ticks"))

        a = Acc()
        var receiptById = [Hash32: Block]()
        var receiptsFor = [Hash32: [Block]]()
        for (id, b) in listed where b.isKind(.receipt) {
            a.seen += 1
            if !trusted.contains(b.author) {
                a.fail("receipt from untrusted notary \(b.author.short)")
                continue
            }
            if let why = problems[id] {
                a.fail("receipt: \(why)")
                continue
            }
            guard let entry = entry(of: b), let tick = b.link(Rel.tick) else { continue }
            guard let t = tickById[tick], t.author == b.author, t.seq == b.seq else {
                a.fail("receipt links tick \(b.seq) which is not in the bundle")
                continue
            }
            if b.timeMs < t.timeMs {
                a.fail("receipt predates the tick it links")
                continue
            }
            receiptById[id] = b
            // a notary that lost a block gives a second receipt for it: the first one counts, in whatever order they come
            if let at = receiptsFor[entry]?.firstIndex(where: { $0.author == b.author }) {
                if b.timeMs < receiptsFor[entry]![at].timeMs { receiptsFor[entry]![at] = b }
            } else {
                receiptsFor[entry, default: []].append(b)
            }
        }
        checks.append(a.done("receipts"))

        a = Acc()
        for (id, b) in listed where !(b.isKind(.tick) || b.isKind(.receipt) || b.isKind(.beacon)) && id != sid {
            if let why = problems[id] { a.fail("\(b.kindName) \(b.seq): \(why)") }
        }
        // from the head back to the open block
        var walked = [(id: Hash32, block: Block)]()
        var reachedOpen = false
        var cur = m.head
        for _ in 0...m.blocks.count {
            guard let b = all[cur] else {
                a.fail("block \(cur.short) of the session chain is not in the bundle")
                break
            }
            a.seen += 1
            if b.isKind(.open) {
                reachedOpen = cur == sid
                break
            }
            let name = "\(b.kindName) \(b.seq)"
            if !b.isKind(.commit), !(b.isKind(.close) && cur == m.head) {
                a.fail("\(name) cannot be on a session chain here")
                break
            }
            if b.author != pk { a.fail("\(name) is not by the session key") }
            if b.link(Rel.session) != sid { a.fail("\(name) belongs to another session") }
            walked.append((cur, b))
            guard let prev = b.link(Rel.prev) else { break }
            if let pb = all[prev], pb.seq == .max || pb.seq + 1 != b.seq { a.fail("\(name) does not follow seq \(pb.seq)") }
            cur = prev
        }
        if !reachedOpen, a.fails.isEmpty { a.fail("the session chain does not end at its open block") }
        walked.reverse()
        let close = walked.last.flatMap { $0.block.isKind(.close) ? $0 : nil }
        var segments = [Segment]()
        var claimed = Set<Hash32>()
        var nextSlot: UInt64 = 0
        // slots are one chain of their own, which starts at the open block
        var lastSlot = sid
        for (id, c) in walked where c.isKind(.commit) {
            let i = c.seq == 0 ? 0 : c.seq - 1
            var slots = [(id: Hash32, block: Block)]()
            for slotId in c.links(Rel.slot) {
                if !claimed.insert(slotId).inserted {
                    a.fail("commit \(i) links a slot another commit links")
                    continue
                }
                guard let s = all[slotId], s.isKind(.slot) else {
                    a.fail("commit \(i) links a slot that is not in the bundle")
                    continue
                }
                if s.author != pk { a.fail("slot \(s.seq) is not by the session key") }
                slots.append((slotId, s))
            }
            slots.sort { $0.block.seq < $1.block.seq }
            for (slotId, s) in slots {
                if s.seq != nextSlot { a.fail("commit \(i): slot seq \(s.seq) where \(nextSlot) was expected") }
                if s.link(Rel.prev) != lastSlot {
                    a.fail("slot \(s.seq) does not follow the slot before it back to this session's open block")
                }
                nextSlot = s.seq &+ 1
                lastSlot = slotId
            }
            segments.append(Segment(id: id, block: c, index: i, slots: slots.map(\.block)))
        }
        checks.append(a.done("chain"))

        // position on the session chain: 0 for the open, seq for a commit
        var order = [sid: UInt64(0)]
        for g in segments { order[g.id] = g.block.seq }

        a = Acc()
        var lastSeq = [Hash32: UInt64]()
        for s in segments.lazy.flatMap(\.slots) {
            a.seen += 1
            let ticks = s.links(Rel.tick)
            if ticks.isEmpty { a.soft([s.seq], "slot \(s.seq) links no tick") }
            var seen = Set<Hash32>()
            for id in ticks {
                guard let t = tickById[id] else {
                    a.fail("slot \(s.seq) links a tick that is missing or untrusted")
                    continue
                }
                if !seen.insert(t.author).inserted { a.fail("slot \(s.seq) links two ticks from one notary") }
                if t.seq < lastSeq[t.author, default: 0] { a.fail("slot \(s.seq) goes back to an older tick") }
                lastSeq[t.author] = t.seq
            }
            var sources = Set<String>()
            for id in s.links(Rel.beacon) {
                if let d = beaconById[id] {
                    if !sources.insert(d.source).inserted { a.fail("slot \(s.seq) links two beacons from one source") }
                } else {
                    a.fail("slot \(s.seq) links a beacon that is not in the bundle")
                }
            }
        }
        // these four are finished once it is known which slots an accepted gap covers
        var openChecks = [(at: Int, name: String, acc: Acc)]()
        func later(_ name: String, _ acc: Acc) {
            openChecks.append((checks.count, name, acc))
            checks.append(Check(name: name, ok: true, detail: ""))
        }
        later("slots.ticks", a)

        func receipt(for entry: Hash32, from notary: Hash32) -> Block? { receiptsFor[entry]?.first { $0.author == notary } }

        a = Acc()
        var ageMax = [Hash32: UInt64]()
        // by each notary's clock, the newest receipt any slot so far has shown the recorder held
        var held = [Hash32: UInt64]()
        var newestNamed: UInt64 = 0
        for g in segments {
            for s in g.slots {
                a.seen += 1
                let links = s.links(Rel.receipt)
                if links.isEmpty { a.fail("slot \(s.seq) links no receipt") }
                // k-of-n: a notary that fell behind contributes an old receipt, which is
                // harmless as long as enough recent ones are mixed in too
                var recent = Set<Hash32>()
                var seen = Set<Hash32>()
                var freshest: UInt64?
                var newest: (order: UInt64, entry: Hash32)?
                // a receipt's age is read against the tick the slot links from the same notary
                var ticks = [Hash32: UInt64]()
                for t in s.links(Rel.tick).compactMap({ tickById[$0] }) { ticks[t.author] = t.timeMs }
                for rid in links {
                    let r = receiptById[rid]
                    if let r, !seen.insert(r.author).inserted { a.fail("slot \(s.seq) links two receipts from one notary") }
                    guard let r, let entry = entry(of: r), let ord = order[entry] else {
                        a.fail("slot \(s.seq) uses a receipt that is not a valid receipt for this session")
                        continue
                    }
                    guard ord < g.block.seq else {
                        a.fail("slot \(s.seq) uses a receipt from its own future")
                        continue
                    }
                    if newest.map({ (ord, entry) > ($0.order, $0.entry) }) ?? true { newest = (ord, entry) }
                    held[r.author] = max(held[r.author] ?? 0, r.timeMs)
                    if let tickMs = ticks[r.author] {
                        let age = tickMs > r.timeMs ? tickMs - r.timeMs : 0
                        freshest = min(freshest ?? age, age)
                        if age <= p.maxReceiptAgeMs { recent.insert(r.author) }
                    }
                }
                // `latest` may only name what a notary has signed for: anything else could be reworked
                let latest = s.links(Rel.latest)
                let receipted = links.contains { receiptById[$0].flatMap(entry(of:)) == latest.first }
                if latest.isEmpty {
                    a.fail("slot \(s.seq) links no latest block")
                } else if latest.count > 1 {
                    a.fail("slot \(s.seq) links more than one latest block")
                } else if !receipted {
                    let why = "slot \(s.seq) names a latest block that none of its receipts is for"
                    if s.link(Rel.tick) != nil {
                        // with a notary in reach only a receipted block will do
                        a.fail(why)
                    } else {
                        // Cut off from every notary a recorder names its newest block as it
                        // is. That is a gap in the timing, and it has to be a real one.
                        a.soft([s.seq], why)
                        if let ord = order[latest[0]], ord < g.block.seq {
                            if ord < newestNamed { a.fail("slot \(s.seq) names a latest block older than an earlier slot named") }
                        } else {
                            a.fail("slot \(s.seq) names a latest block that is not an earlier block of this session")
                        }
                        let ages = held.compactMap { notary, heldMs in
                            receipt(for: g.id, from: notary).map { $0.timeMs > heldMs ? $0.timeMs - heldMs : 0 }
                        }
                        if let age = ages.min(), age <= p.maxReceiptAgeMs {
                            a.fail("slot \(s.seq) claims an outage while holding a receipt at most \(age) ms old")
                        }
                    }
                } else if let newest, newest.entry != latest[0] {
                    a.fail("slot \(s.seq) names a latest block older than one of its receipts is for")
                }
                newestNamed = max(newestNamed, latest.first.flatMap { order[$0] } ?? 0)
                if let freshest { ageMax[g.id] = max(ageMax[g.id] ?? 0, freshest) }
                if recent.count < p.minNotaries {
                    a.soft([s.seq], "slot \(s.seq) mixes in \(recent.count) receipts no more than \(p.maxReceiptAgeMs) ms old, needs \(p.minNotaries)")
                }
            }
        }
        later("slots.receipts", a)

        a = Acc()
        var entries: [(name: String, id: Hash32)] = [("open", sid)]
        entries += segments.map { ("commit \($0.index)", $0.id) }
        if let close { entries.append(("close", close.id)) }
        for (name, id) in entries {
            a.seen += 1
            let n = receiptsFor[id]?.count ?? 0
            if n < p.minNotaries { a.fail("\(name) has \(n) valid receipts, needs \(p.minNotaries)") }
        }
        var lastRecv = [Hash32: UInt64]()
        for (name, id) in entries {
            for r in receiptsFor[id] ?? [] {
                if r.timeMs < lastRecv[r.author, default: 0] { a.fail("\(name) was received before its predecessor") }
                lastRecv[r.author] = r.timeMs
            }
        }
        checks.append(a.done("receipts.coverage"))

        a = Acc()
        func window(_ what: String, entry: Hash32, linker: Block) -> (tick: UInt64?, worst: Int64?) {
            var good = 0
            var tickTime: UInt64?
            var worst: Int64?
            var why = "no notary supplied both the tick and the receipt"
            for id in linker.links(Rel.tick) {
                guard let t = tickById[id] else {
                    // a slot's are judged by `slots.ticks`
                    if linker.isKind(.open) { a.fail("\(what) links a tick that is missing or untrusted") }
                    continue
                }
                guard let r = receipt(for: entry, from: t.author) else { continue }
                let w = apart(r.timeMs, t.timeMs)
                // link order is id order, so take the newest rather than whichever came last
                tickTime = max(tickTime ?? 0, t.timeMs)
                worst = max(worst ?? w, w)
                if t.seq > r.seq || w < 0 {
                    why = "links tick \(t.seq) which did not exist when it was received"
                } else if UInt64(w) > p.maxWindowMs {
                    why = "window \(w) ms exceeds \(p.maxWindowMs) ms"
                } else {
                    good += 1
                }
            }
            if good < p.minNotaries { a.soft(linker.isKind(.slot) ? [linker.seq] : [], "\(what): \(why)") }
            return (tickTime, worst)
        }

        a.seen += 1
        if let open { _ = window("open", entry: sid, linker: open) }
        func file(of id: Hash32) -> String? { m.files[id.hex].flatMap { $0.contains("/") || $0.contains("..") ? nil : $0 } }
        let slotMs = od?.slotMs ?? 0, steady = (od?.emitters ?? 0) & Proto.emitSteady != 0
        // the seeds are one running mix, so they are derived once, in slot order
        let chain = segments.flatMap(\.slots)
        let own = Dictionary(zip(chain.map(\.seq), Pattern.own(session: sid, slots: chain)), uniquingKeysWith: { $1 })
        var segmentReports = [SegmentReport]()
        var slotReports = [SlotReport]()
        for g in segments {
            var lo: Int64?
            var hi: Int64?
            for s in g.slots {
                a.seen += 1
                let (tickTime, w) = window("commit \(g.index) slot \(s.seq)", entry: g.id, linker: s)
                if let w {
                    lo = min(lo ?? w, w)
                    hi = max(hi ?? w, w)
                }
                for used in s.links(Rel.receipt).compactMap({ receiptById[$0] }) {
                    if let mine = receipt(for: g.id, from: used.author), used.timeMs > mine.timeMs {
                        a.fail("slot \(s.seq) uses a receipt issued after its own commit")
                    }
                }
                var mine = own[s.seq]!
                if steady { mine.symbol = 0 }
                let (up, low) = (Pattern.epoch(s.seq, slotMs: slotMs), Pattern.epoch2(s.seq, slotMs: slotMs))
                slotReports.append(SlotReport(
                    index: s.seq, epoch: up, epoch2: low, commitIndex: g.index, tMs: s.timeMs,
                    shown: mine.shown(upper: own[up] ?? mine, lower: own[low] ?? mine), tickTimeMs: tickTime, windowMs: w, 
                    lowerText: steady && low == s.seq ? Pattern.heldText(session: sid, seq: s.seq, seed: mine.seed) : nil))
            }
            let rs = receiptsFor[g.id] ?? []
            segmentReports.append(SegmentReport(
                index: g.index, commit: g.id, slots: g.slots.count, notaries: rs.count, recvTimeMs: rs.map(\.timeMs).min(),
                windowMsMin: lo, windowMsMax: hi, receiptAgeMsMax: ageMax[g.id],
                parts: g.block.rawLinks.map { l in
                    PartReport(rel: Rel.name(l.rel) ?? "unknown", id: l.id, len: l.len, file: file(of: l.id).map { "parts/\($0)" })
                }))
        }
        // Slots that failed a test of liveness are unanchored. A run of them is a gap,
        // as long as the last tick before it and the first receipt after it say it was.
        let unanchored = Set((openChecks.map(\.acc) + [a]).flatMap { $0.fails.flatMap(\.slots) })
        var gaps = [GapReport]()
        // the slots of an accepted gap, and how long it was
        var accepted = [UInt64: UInt64]()
        var ticked = [Hash32: UInt64]()
        func saw(_ b: Block) {
            for t in b.links(Rel.tick).compactMap({ tickById[$0] }) { ticked[t.author] = max(ticked[t.author] ?? 0, t.timeMs) }
        }
        if let open { saw(open) }
        var run: (first: Int, before: [Hash32: UInt64])?
        let inOrder = segments.flatMap { g in g.slots.map { (slot: $0, commit: g.id) } }
        for (i, x) in inOrder.enumerated() {
            guard unanchored.contains(x.slot.seq) else {
                saw(x.slot)
                continue
            }
            // its own tick may be fresh again, which says nothing about how long nobody was there
            let (first, before) = run ?? (i, ticked)
            let from = inOrder[first].slot.seq
            run = nil
            saw(x.slot)
            if i + 1 < inOrder.count, unanchored.contains(inOrder[i + 1].slot.seq) {
                run = (first, before)
                continue
            }
            // each notary's reading of the gap; enough of them have to agree it was this short
            let spans = before.compactMap { notary, tickMs -> UInt64? in
                receipt(for: x.commit, from: notary).flatMap { $0.timeMs >= tickMs ? $0.timeMs - tickMs : nil }
            }.sorted()
            let need = max(p.minNotaries, 1) - 1
            let ms = need < spans.count ? spans[need] : nil
            if p.maxGapMs > 0 {
                if let ms, ms <= p.maxGapMs {
                    for y in inOrder[first...i] { accepted[y.slot.seq] = ms }
                } else if let ms {
                    a.lead("slots \(from) to \(x.slot.seq) are unanchored for \(ms) ms, more than \(p.maxGapMs) ms")
                } else {
                    a.lead("slots \(from) to \(x.slot.seq) are unanchored and too few notaries bound the gap")
                }
            }
            gaps.append(GapReport(fromSlot: from, toSlot: x.slot.seq, ms: ms))
        }
        for i in slotReports.indices { slotReports[i].anchored = !unanchored.contains(slotReports[i].index) }
        later("timing.window", a)

        // challenges keep coming: one pattern followed by slot-less commits is not a session
        a = Acc()
        let bound = plus(od.map { UInt64($0.slotMs) + 2 * UInt64($0.segmentMs) } ?? 0, p.maxWindowMs)
        func near(_ slots: [UInt64], _ what: String, _ from: Segment, _ to: Segment) {
            a.seen += 1
            if from.id == to.id { return }
            // a gap excuses what is as long as it was, not a stretch without patterns beside it
            let excused = plus(bound, slots.compactMap { accepted[$0] }.max() ?? 0)
            var good = 0, short = 0, long = 0
            var why = "no notary receipted both commits"
            for r in receiptsFor[to.id] ?? [] {
                guard let f = receipt(for: from.id, from: r.author) else { continue }
                let gap = r.timeMs > f.timeMs ? r.timeMs - f.timeMs : 0
                if gap <= bound { good += 1 } else { why = "\(gap) ms apart, more than \(bound) ms" }
                if gap <= excused { short += 1 } else { long += 1 }
            }
            // receipts on either side of a gap are as far apart as the gap is long
            if good < p.minNotaries { a.soft(long > 0 && short < p.minNotaries ? [] : slots, "\(what): commits \(from.index) and \(to.index): \(why)") }
        }
        let linking = segments.flatMap { g in g.slots.map { (seq: $0.seq, segment: g) } }
        for (x, y) in zip(linking, linking.dropFirst()) { near([x.seq, y.seq], "slots \(x.seq) and \(y.seq)", x.segment, y.segment) }
        if let last = segments.last {
            if let l = linking.last { near([l.seq], "after slot \(l.seq)", l.segment, last) } else { a.fail("no commit links a slot") }
        }
        later("slots.cadence", a)

        // The same notary has to have been there for the last pattern, the last commit and the close, each soon
        // after the other: one that came back later and got them all at once knows nothing of the end.
        let end = segments.last?.id ?? sid
        let closed = close.map { c in
            let inTime = (receiptsFor[c.id] ?? []).filter { r in
                guard let last = receipt(for: end, from: r.author), r.timeMs <= plus(last.timeMs, bound) else { return false }
                guard let x = inOrder.last else { return true }
                let newest = x.slot.links(Rel.tick).compactMap { tickById[$0] }.filter { $0.author == r.author }.map(\.timeMs).max()
                guard let newest, let seen = receipt(for: x.commit, from: r.author) else { return false }
                return seen.timeMs <= plus(newest, p.maxWindowMs) && last.timeMs <= plus(seen.timeMs, bound)
            }
            return inTime.count >= max(p.minNotaries, 1)
        } ?? false
        for c in openChecks { checks[c.at] = c.acc.done(c.name, past: accepted) }

        a = Acc()
        var pat = Acc()
        var anySynthetic = false
        var missing = 0, needed = 0
        var described: Data?
        for g in segments {
            for part in g.block.rawLinks {
                guard let data = file(of: part.id).flatMap(read) else {
                    missing += 1
                    // an info part may be kept back, such as the place
                    if part.rel != Rel.info { needed += 1 }
                    continue
                }
                a.seen += 1
                if H(data) != part.id || UInt64(data.count) != part.len {
                    a.fail("commit \(g.index) \(Rel.name(part.rel) ?? "part") does not match its committed hash")
                    continue
                }
                if part.rel == Rel.info, data.starts(with: capturePart) { described = Data(data.dropFirst(capturePart.count)) }
                if part.rel == Rel.synthetic {
                    anySynthetic = true
                    pat.seen += 1
                    let shown = Pattern.parseSynthetic([UInt8](data))
                    let same = shown.map { got in
                        got.count == g.slots.count && zip(got, g.slots).allSatisfy { $0.0 == UInt32(truncatingIfNeeded: $1.seq) && $0.1 == own[$1.seq]!.seed }
                    }
                    if same != true { pat.fail("commit \(g.index): displayed pattern is not the one the slots derive") }
                }
            }
        }
        let verified = a.seen - a.fails.count
        if needed > 0, a.seen > 0 { a.fail("\(needed) of \(a.seen + missing) files are missing") }
        var parts = a.done("parts")
        if parts.ok { parts = Check(name: "parts", ok: true, detail: "\(verified) verified, \(missing) not supplied") }
        checks.append(parts)
        if anySynthetic { checks.append(pat.done("pattern.synthetic")) }

        // What timestamp services said about the ticks in this bundle. Only what a token states is
        // read: no signature or certificate chain is verified.
        a = Acc()
        var pending = 0
        var offsets = [Int64]()
        for (id, b) in listed {
            guard let d = beaconById[id], Timestamp.isService(d.source) else { continue }
            a.seen += 1
            let covered = b.link(Rel.tick)
            do {
                guard let stamp = try Timestamp.read(d.source, d.value) else {
                    pending += 1
                    continue
                }
                if covered?.bytes != stamp.covers {
                    a.fail("\(d.source) \(b.seq): not for the tick it links")
                } else if stamp.timeMs != b.seq {
                    a.fail("\(d.source) \(b.seq): the service's time is \(stamp.timeMs)")
                } else if let t = covered.flatMap({ tickById[$0] }) {
                    offsets.append(apart(stamp.timeMs, t.timeMs))
                }
            } catch {
                a.fail("\(d.source) \(b.seq): \(error)")
            }
        }
        if a.seen > 0 {
            var c = a.done("beacons.timestamps")
            if c.ok {
                let spread = offsets.isEmpty ? "none for a tick in the bundle"
                    : "service time \(offsets.min()!)..\(offsets.max()!) ms after the notary's for \(offsets.count)"
                c = Check(name: c.name, ok: true, detail: "\(a.seen) read, \(spread); \(pending) pending attestations not read; signatures not verified")
            }
            checks.append(c)
        }

        let prompted = (od?.emitters ?? 0) & Proto.emitActions != 0
        let actions = slotReports.filter { prompted && Pattern.asks($0.index, slotMs: slotMs) }
            .map { ActionReport(slot: $0.index, tMs: $0.tMs, index: Pattern.action($0.shown.seed)) }
        let told = read(captureFile)
        let capture = told.map { told in described.map { $0 == told ? "signed" : "changed" } ?? "unsigned" }
        if described != nil, told != nil {
            a = Acc()
            a.seen = 1
            if capture == "changed" { a.fail("capture.json is not the one that was committed to") }
            checks.append(a.done("capture"))
        }

        a = Acc()
        let belong = belonging(walked.map(\.id) + [sid], all)
        var there = Set<Hash32>()
        for (id, b) in listed {
            a.seen += 1
            if !there.insert(id).inserted {
                a.fail("\(b.kindName) \(b.seq) is there twice")
            } else if !belong.contains(id) {
                a.fail("nothing in the recording leads to \(b.kindName) \(b.seq)")
            }
        }
        let raw = Set(segments.flatMap { $0.block.rawLinks.map(\.id.hex) })
        for (id, name) in m.files.sorted(by: { $0.key < $1.key }) where !raw.contains(id) {
            a.seen += 1
            a.fail("no commit has the file \(name) (\(id.prefix(8)))")
        }
        checks.append(a.done("bundle"))

        let (shown, carried) = Evidence.check(m, trusted: p.trusted)
        checks += shown
        return Report(
            ok: checks.allSatisfy(\.ok), session: sid, sessionKey: pk, mode: od?.mode ?? 0, emitters: od?.emitters ?? 0,
            notaries: Set(receiptById.values.map(\.author)).sorted(), checks: checks, segments: segmentReports, slots: slotReports, gaps: gaps, actions: actions,
            partsVerified: verified, partsMissing: missing, capture: capture, closed: closed, evidence: carried)
    }
}

// The same JSON as `alethes verify --json`.
public extension Report {
    private static func orNull(_ v: Any?) -> Any { v ?? NSNull() }

    static func json(_ checks: [Check]) -> [[String: Any]] {
        checks.map { ["name": $0.name, "ok": $0.ok, "detail": $0.detail] }
    }

    var json: [String: Any] {
        var all: [String: Any] = [
            "ok": ok, "session": session.hex, "session_pk": sessionKey.hex, "mode": Int(mode), "emitters": Int(emitters),
            "witnesses": notaries.map(\.hex), "notaries": notaries.map(\.hex), "checks": Self.json(checks),
            "parts_verified": partsVerified, "parts_missing": partsMissing, "closed": closed, "evidence": evidence.json,
            "segments": segments.map { g -> [String: Any] in
                [
                    "index": g.index, "commit": g.commit.hex, "slots": g.slots, "witnesses": g.notaries, "notaries": g.notaries,
                    "recv_time_ms": Self.orNull(g.recvTimeMs), "window_ms_min": Self.orNull(g.windowMsMin),
                    "window_ms_max": Self.orNull(g.windowMsMax), "receipt_age_ms_max": Self.orNull(g.receiptAgeMsMax),
                    "parts": g.parts.map { ["rel": $0.rel, "id": $0.id.hex, "len": $0.len, "file": Self.orNull($0.file)] as [String: Any] },
                ]
            },
            "slots": slots.map { s -> [String: Any] in
                (s.lowerText.map { ["qr2": $0] } ?? [:]).merging([
                    "index": s.index, "epoch": s.epoch, "epoch2": s.epoch2, "commit_index": s.commitIndex, "t_ms": s.tMs,
                    "seed": s.shown.seed.hex, "color_index": Int(s.shown.upperIndex), "color_name": s.shown.upperName,
                    "rgb": s.shown.upperRGB.map(Int.init), "color2_index": Int(s.shown.lowerIndex), "color2_name": s.shown.lowerName,
                    "rgb2": s.shown.lowerRGB.map(Int.init), "torch_level": s.shown.torchLevel, "qr": s.shown.qr,
                    "symbol": Int(s.shown.symbol), "tick_time_ms": Self.orNull(s.tickTimeMs), "window_ms": Self.orNull(s.windowMs),
                    "anchored": s.anchored,
                ] as [String: Any]) { a, _ in a }
            },
            "gaps": gaps.map { ["from_slot": $0.fromSlot, "to_slot": $0.toSlot, "ms": Self.orNull($0.ms)] as [String: Any] },
        ]
        if let capture { all["capture"] = capture }
        if !actions.isEmpty {
            all["actions"] = actions.map { ["slot": $0.slot, "t_ms": $0.tMs, "index": $0.index, "name": $0.name] as [String: Any] }
        }
        return all
    }
}
