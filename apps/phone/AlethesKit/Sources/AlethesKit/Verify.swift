import Foundation

public struct Policy: Codable, Sendable {
    public var trusted: [Hash32]
    public var minWitnesses: Int
    public var maxWindowMs: UInt64
    public var maxReceiptLag: UInt32
    public var minSlotMs: UInt32

    public init(trusted: [Hash32] = [], minWitnesses: Int = 1, maxWindowMs: UInt64 = 5000, maxReceiptLag: UInt32 = 3, minSlotMs: UInt32 = 400) {
        self.trusted = trusted
        self.minWitnesses = minWitnesses
        self.maxWindowMs = maxWindowMs
        self.maxReceiptLag = maxReceiptLag
        self.minSlotMs = minSlotMs
    }

    enum CodingKeys: String, CodingKey {
        case trusted
        case minWitnesses = "min_witnesses"
        case maxWindowMs = "max_window_ms"
        case maxReceiptLag = "max_receipt_lag"
        case minSlotMs = "min_slot_ms"
    }
}

public struct Check: Codable, Sendable, Equatable {
    public var name: String
    public var ok: Bool
    public var detail: String

    public init(name: String, ok: Bool, detail: String) {
        self.name = name
        self.ok = ok
        self.detail = detail
    }
}

// Optionals are written as null, as serde does, so reports compare equal across implementations.
public struct SegmentReport: Codable, Sendable {
    public var index: UInt32
    public var commit: Hash32
    public var slots: Int
    public var witnesses: Int
    public var recvTimeMs: UInt64?
    public var windowMsMin: Int64?
    public var windowMsMax: Int64?
    public var receiptLagMax: UInt32?

    enum CodingKeys: String, CodingKey {
        case index, commit, slots, witnesses
        case recvTimeMs = "recv_time_ms"
        case windowMsMin = "window_ms_min"
        case windowMsMax = "window_ms_max"
        case receiptLagMax = "receipt_lag_max"
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(index, forKey: .index)
        try c.encode(commit, forKey: .commit)
        try c.encode(slots, forKey: .slots)
        try c.encode(witnesses, forKey: .witnesses)
        try c.encode(recvTimeMs, forKey: .recvTimeMs)
        try c.encode(windowMsMin, forKey: .windowMsMin)
        try c.encode(windowMsMax, forKey: .windowMsMax)
        try c.encode(receiptLagMax, forKey: .receiptLagMax)
    }
}

public struct SlotReport: Codable, Sendable {
    public var index: UInt32
    public var commitIndex: UInt32
    public var tMs: UInt64
    public var seed: Hash32
    public var colorIndex: UInt8
    public var colorName: String
    public var rgb: [UInt8]
    public var torchLevel: Double
    public var qr: String
    public var qr2: String
    public var tickTimeMs: UInt64?
    public var windowMs: Int64?

    enum CodingKeys: String, CodingKey {
        case index, seed, rgb, qr, qr2
        case commitIndex = "commit_index"
        case tMs = "t_ms"
        case colorIndex = "color_index"
        case colorName = "color_name"
        case torchLevel = "torch_level"
        case tickTimeMs = "tick_time_ms"
        case windowMs = "window_ms"
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(index, forKey: .index)
        try c.encode(commitIndex, forKey: .commitIndex)
        try c.encode(tMs, forKey: .tMs)
        try c.encode(seed, forKey: .seed)
        try c.encode(colorIndex, forKey: .colorIndex)
        try c.encode(colorName, forKey: .colorName)
        try c.encode(rgb, forKey: .rgb)
        try c.encode(torchLevel, forKey: .torchLevel)
        try c.encode(qr, forKey: .qr)
        try c.encode(qr2, forKey: .qr2)
        try c.encode(tickTimeMs, forKey: .tickTimeMs)
        try c.encode(windowMs, forKey: .windowMs)
    }
}

public struct Report: Codable, Sendable {
    public var ok: Bool
    public var session: Hash32
    public var sessionPk: Hash32
    public var mode: UInt8
    public var emitters: UInt8
    public var witnesses: [Hash32]
    public var checks: [Check]
    public var segments: [SegmentReport]
    public var slots: [SlotReport]
    public var partsVerified: Int
    public var partsMissing: Int

    enum CodingKeys: String, CodingKey {
        case ok, session, mode, emitters, witnesses, checks, segments, slots
        case sessionPk = "session_pk"
        case partsVerified = "parts_verified"
        case partsMissing = "parts_missing"
    }

    public var failed: [String] { checks.filter { !$0.ok }.map(\.name) }
}

struct Acc {
    var fails: [String] = []
    var seen = 0

    mutating func fail(_ msg: String) {
        fails.append(msg)
    }

    func done(_ name: String) -> Check {
        if fails.isEmpty {
            return Check(name: name, ok: true, detail: "\(seen) checked")
        }
        var d = fails.prefix(3).joined(separator: "; ")
        let more = fails.count - 3
        if more > 0 {
            d += "; and \(more) more"
        }
        return Check(name: name, ok: false, detail: d)
    }
}

public enum Verifier {
    // Port of alethes-core verify.rs: same checks, same order, same detail strings.
    public static func verify(_ m: Manifest, partsDir: URL?, policy p: Policy) -> Report {
        let sid = m.open.id
        let pk = m.open.body.sessionPk
        let o = m.open.body
        let trusted = Set(p.trusted)
        var checks = [Check]()

        var a = Acc(seen: 1)
        if !m.open.verify(pk) {
            a.fail("session open signature does not verify")
        }
        if m.version != Proto.version || o.version != Proto.version {
            a.fail("unsupported version")
        }
        if o.slotMs < p.minSlotMs {
            a.fail("slot_ms \(o.slotMs) is below the minimum \(p.minSlotMs)")
        }
        if o.segmentMs < o.slotMs {
            a.fail("segment shorter than a slot")
        }
        if o.mode != Proto.modeFace && o.mode != Proto.modeMirror {
            a.fail("unknown mode \(o.mode)")
        }
        if o.ticks.isEmpty {
            a.fail("open references no ticks")
        }
        checks.append(a.done("open"))

        a = Acc()
        if trusted.isEmpty {
            a.fail("no trusted witnesses configured")
        }
        var tickById = [Hash32: Tick]()
        for t in m.ticks {
            a.seen += 1
            if !trusted.contains(t.body.witness) {
                a.fail("tick \(t.body.seq) is from untrusted witness \(t.body.witness.short)")
            } else if !t.verify(t.body.witness) {
                a.fail("tick \(t.body.seq) signature does not verify")
            } else {
                tickById[t.id] = t.body
            }
        }
        checks.append(a.done("ticks"))

        a = Acc()
        var receiptById = [Hash32: Receipt]()
        var receiptsFor = [Hash32: [Receipt]]()
        for r in m.receipts {
            a.seen += 1
            let b = r.body
            if !trusted.contains(b.witness) {
                a.fail("receipt from untrusted witness \(b.witness.short)")
                continue
            }
            if !r.verify(b.witness) {
                a.fail("receipt signature does not verify")
                continue
            }
            if let t = tickById[b.tickId], t.witness == b.witness, t.seq == b.tickSeq {
                if b.recvTimeMs < t.timeMs {
                    a.fail("receipt predates the tick it names")
                    continue
                }
            } else {
                a.fail("receipt names tick \(b.tickSeq) which is not in the bundle")
                continue
            }
            receiptById[r.id] = b
            if !(receiptsFor[b.entry] ?? []).contains(where: { $0.witness == b.witness }) {
                receiptsFor[b.entry, default: []].append(b)
            }
        }
        checks.append(a.done("receipts"))

        var order: [Hash32: Int64] = [sid: -1]
        a = Acc()
        var prev = sid
        for (i, c) in m.commits.enumerated() {
            a.seen += 1
            let b = c.body
            if !c.verify(pk) {
                a.fail("commit \(i) is not signed by the session key")
            }
            if b.session != sid {
                a.fail("commit \(i) belongs to another session")
            }
            if Int(b.index) != i {
                a.fail("commit at position \(i) has index \(b.index)")
            }
            if b.prev != prev {
                a.fail("commit \(i) does not extend its predecessor")
            }
            prev = c.id
            order[prev] = Int64(i)
        }
        if let cl = m.close {
            a.seen += 1
            let b = cl.body
            if !cl.verify(pk) || b.session != sid {
                a.fail("close is not signed for this session")
            }
            if Int(b.count) != m.commits.count || b.last != prev {
                a.fail("close does not match the final commit")
            }
        }
        checks.append(a.done("chain"))

        a = Acc()
        var nextSlot: UInt32 = 0
        var lastSeq = [Hash32: UInt64]()
        for c in m.commits {
            let i = c.body.index
            if c.body.slots.isEmpty {
                a.fail("commit \(i) has no slots")
            }
            for s in c.body.slots {
                a.seen += 1
                if s.index != nextSlot {
                    a.fail("commit \(i): slot index \(s.index) where \(nextSlot) was expected")
                }
                nextSlot = s.index &+ 1
                if s.ticks.isEmpty {
                    a.fail("slot \(s.index) names no tick")
                }
                var seenW = Set<Hash32>()
                for tr in s.ticks {
                    if !seenW.insert(tr.witness).inserted {
                        a.fail("slot \(s.index) names one witness twice")
                    }
                    if let t = tickById[tr.id], t.witness == tr.witness, t.seq == tr.seq {
                        if tr.seq < lastSeq[tr.witness, default: 0] {
                            a.fail("slot \(s.index) goes back to an older tick")
                        }
                        lastSeq[tr.witness] = tr.seq
                    } else {
                        a.fail("slot \(s.index) names a tick that is missing or untrusted")
                    }
                }
            }
        }
        checks.append(a.done("slots.ticks"))

        a = Acc()
        var lagMax = [UInt32: UInt32]()
        for c in m.commits {
            let i = c.body.index
            for s in c.body.slots {
                a.seen += 1
                if s.receipts.isEmpty {
                    a.fail("slot \(s.index) folds in no receipt")
                }
                // k-of-n: an old receipt from a witness that fell behind is harmless
                // as long as enough recent ones are folded in too
                var recent = Set<Hash32>()
                var freshest: UInt32?
                for rid in s.receipts {
                    guard let r = receiptById[rid], let ord = order[r.entry] else {
                        a.fail("slot \(s.index) uses a receipt that is not a valid receipt for this session")
                        continue
                    }
                    if ord < Int64(i) {
                        let lag = UInt32(Int64(i) - ord)
                        freshest = freshest.map { min($0, lag) } ?? lag
                        if lag <= p.maxReceiptLag {
                            recent.insert(r.witness)
                        }
                    } else {
                        a.fail("slot \(s.index) uses a receipt from its own future")
                    }
                }
                if let lag = freshest {
                    lagMax[i] = max(lagMax[i, default: 0], lag)
                }
                if recent.count < p.minWitnesses {
                    a.fail("slot \(s.index) folds in \(recent.count) receipts no more than \(p.maxReceiptLag) commits old, needs \(p.minWitnesses)")
                }
            }
        }
        checks.append(a.done("slots.receipts"))

        a = Acc()
        var entryIds: [(String, Hash32)] = [("open", sid)]
        entryIds.append(contentsOf: m.commits.map { ("commit \($0.body.index)", $0.id) })
        if let cl = m.close {
            entryIds.append(("close", cl.id))
        }
        for (name, id) in entryIds {
            a.seen += 1
            let n = receiptsFor[id]?.count ?? 0
            if n < p.minWitnesses {
                a.fail("\(name) has \(n) valid receipts, needs \(p.minWitnesses)")
            }
        }
        var lastRecv = [Hash32: UInt64]()
        for (name, id) in entryIds {
            for r in receiptsFor[id] ?? [] {
                if r.recvTimeMs < lastRecv[r.witness, default: 0] {
                    a.fail("\(name) was received before its predecessor")
                }
                lastRecv[r.witness] = r.recvTimeMs
            }
        }
        checks.append(a.done("receipts.coverage"))

        func receiptFrom(_ entry: Hash32, _ witness: Hash32) -> Receipt? {
            receiptsFor[entry]?.first { $0.witness == witness }
        }
        a = Acc()
        func windowOf(_ what: String, _ entry: Hash32, _ ticks: [TickRef]) -> (UInt64?, Int64?) {
            var good = 0
            var tickTime: UInt64?
            var worst: Int64?
            var why = "no witness supplied both the tick and the receipt"
            for tr in ticks {
                guard let t = tickById[tr.id], let r = receiptFrom(entry, tr.witness) else { continue }
                let w = Int64(bitPattern: r.recvTimeMs) &- Int64(bitPattern: t.timeMs)
                tickTime = t.timeMs
                worst = worst.map { max($0, w) } ?? w
                if tr.seq > r.tickSeq || w < 0 {
                    why = "names tick \(tr.seq) which did not exist when it was received"
                } else if UInt64(w) > p.maxWindowMs {
                    why = "window \(w) ms exceeds \(p.maxWindowMs) ms"
                } else {
                    good += 1
                }
            }
            if good < p.minWitnesses {
                a.fail("\(what): \(why)")
            }
            return (tickTime, worst)
        }

        a.seen += 1
        _ = windowOf("open", sid, o.ticks)
        var segments = [SegmentReport]()
        var slots = [SlotReport]()
        for c in m.commits {
            let cid = c.id
            let i = c.body.index
            var wmin: Int64?
            var wmax: Int64?
            for s in c.body.slots {
                a.seen += 1
                let (tickTime, w) = windowOf("commit \(i) slot \(s.index)", cid, s.ticks)
                if let w {
                    wmin = wmin.map { min($0, w) } ?? w
                    wmax = wmax.map { max($0, w) } ?? w
                }
                for rid in s.receipts {
                    guard let used = receiptById[rid] else { continue }
                    if let mine = receiptFrom(cid, used.witness), used.recvTimeMs > mine.recvTimeMs {
                        a.fail("slot \(s.index) uses a receipt issued after its own commit")
                    }
                }
                let pat = Pattern(session: sid, slot: s)
                slots.append(SlotReport(index: s.index, commitIndex: i, tMs: s.tMs, seed: pat.seed, colorIndex: pat.colorIndex, colorName: pat.colorName, rgb: pat.rgb, torchLevel: pat.torchLevel, qr: pat.qr, qr2: pat.qr2, tickTimeMs: tickTime, windowMs: w))
            }
            let rs = receiptsFor[cid]
            segments.append(SegmentReport(index: i, commit: cid, slots: c.body.slots.count, witnesses: rs?.count ?? 0, recvTimeMs: rs?.map(\.recvTimeMs).min(), windowMsMin: wmin, windowMsMax: wmax, receiptLagMax: lagMax[i]))
        }
        checks.append(a.done("timing.window"))

        a = Acc()
        var pat = Acc()
        var anySynthetic = false
        var missing = 0
        for c in m.commits {
            for part in c.body.parts {
                var data: Data?
                if let dir = partsDir, let name = m.parts[part.hash.hex], !name.contains("/"), !name.contains("..") {
                    data = try? Data(contentsOf: dir.appendingPathComponent(name))
                }
                guard let data else {
                    missing += 1
                    continue
                }
                a.seen += 1
                if H(data) != part.hash || UInt64(data.count) != part.len {
                    a.fail("commit \(c.body.index) part kind \(part.kind) does not match its committed hash")
                    continue
                }
                if part.kind == Proto.partSynthetic {
                    anySynthetic = true
                    pat.seen += 1
                    let want = c.body.slots.map { ($0.index, Pattern.slotSeed(session: sid, slot: $0)) }
                    let got = Synthetic.parse(Array(data))
                    if got == nil || !got!.elementsEqual(want, by: { $0.0 == $1.0 && $0.1 == $1.1 }) {
                        pat.fail("commit \(c.body.index): displayed pattern is not the one the slots derive")
                    }
                }
            }
        }
        let partsVerified = a.seen - a.fails.count
        var parts = a.done("parts")
        if parts.ok {
            parts.detail = "\(partsVerified) verified, \(missing) not supplied"
        }
        checks.append(parts)
        if anySynthetic {
            checks.append(pat.done("pattern.synthetic"))
        }

        let witnesses = Array(Set(receiptById.values.map(\.witness))).sorted()

        return Report(ok: checks.allSatisfy(\.ok), session: sid, sessionPk: pk, mode: o.mode, emitters: o.emitters, witnesses: witnesses, checks: checks, segments: segments, slots: slots, partsVerified: partsVerified, partsMissing: missing)
    }

    public static func verify(bundle dir: URL, policy: Policy) throws -> Report {
        let m = try Manifest.load(dir: dir)
        return verify(m, partsDir: dir.appendingPathComponent("parts"), policy: policy)
    }
}
