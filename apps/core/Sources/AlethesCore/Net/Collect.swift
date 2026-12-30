import Foundation

// Fetches, once, what a verifier would otherwise ask the notaries for, so that a recording carries it.
// What they do not give in time is left out, and an examiner that can reach them adds it.
public enum Collect {
    // notaries link each other about once a second
    static let linkedAfter = 2.5, coveredAfter = 3.0, again = 0.1
    static let others = 2000

    private struct Shown {
        let endpoint: NotaryEndpoint
        var log: NotaryLog
        let needed: ClosedRange<UInt64>
        var last: UInt64 { log.ticks.keys.max()! }
        // of the last tick needed
        var endMs: UInt64 { log.ticks[needed.upperBound]?.block.timeMs ?? 0 }
    }

    // To the recording in this folder, once it is over. Whether the recording has evidence now, however much.
    // `all` is for every receipt and every tick, instead of the few that are drawn.
    @discardableResult
    public static func add(to dir: URL, notaries: [NotaryEndpoint], all: Bool = false) async throws -> Bool {
        var m = try Manifest(directory: dir)
        let keys = signers(m)
        let (checks, before) = Evidence.check(m, trusted: keys)
        if checks.allSatisfy(\.ok) && before.complete && (!all || before.every == 1) { return true }
        let had = m.evidence
        guard let e = await evidence(for: m, notaries: notaries, all: all) else { return had != nil }
        m.evidence = e
        try m.save(to: dir)
        return true
    }

    // Fetches the ticks and leaves of the receipts that are drawn. Gives back ticks a notary signed twice, differently.
    private static func drawn(_ m: Manifest, _ keys: [Hash32], _ had: [Signed], _ shown: inout [Shown], _ every: UInt32) async -> [Signed] {
        let draw = Draw(m, keys), deciding = draw.deciding
        let twice = await fetch(&shown, deciding)
        // one that does not answer now decided all the same
        let ids = deciding.compactMap { d -> Hash32? in
            let held = shown.first { $0.log.notary == d.notary }?.log.ticks[d.tick]
            return (held ?? had.first { $0.block.author == d.notary && $0.block.seq == d.tick })?.id
        }
        return twice + (await fetch(&shown, draw.shown(every, ids).map { ($0.block.author, Evidence.covering($0.block)) }))
    }

    private static func fetch(_ shown: inout [Shown], _ wanted: [(notary: Hash32, tick: UInt64)]) async -> [Signed] {
        var twice = [Signed]()
        for (i, s) in shown.enumerated() {
            let seqs = Set(wanted.filter { $0.notary == s.log.notary && s.log.leaves[$0.tick] == nil }.map(\.tick)).sorted()
            for start in stride(from: 0, to: seqs.count, by: 16) {
                let got = await withTaskGroup(of: (tick: Signed, leaves: [Hash32])?.self) { g in
                    for seq in seqs.dropFirst(start).prefix(16) { g.addTask { await Online.tick(s.endpoint, seq) } }
                    return await g.reduce(into: [(tick: Signed, leaves: [Hash32])]()) { if let t = $1 { $0.append(t) } }
                }
                for t in got where t.tick.block.author == s.log.notary && t.tick.block.isKind(.tick) && t.tick.problem() == nil {
                    if let before = shown[i].log.ticks.updateValue(t.tick, forKey: t.tick.block.seq), before.id != t.tick.id { twice += [before, t.tick] }
                    shown[i].log.leaves[t.tick.block.seq] = t.leaves
                }
            }
        }
        return twice
    }

    // Every notary that signed counts, also one that cannot be reached now.
    private static func signers(_ m: Manifest) -> [Hash32] {
        Set(m.blocks.filter { $0.block.isKind(.receipt) || $0.block.isKind(.tick) }.map(\.block.author)).sorted()
    }

    // What the recording had and was right stays. Nil if there is nothing to add.
    static func evidence(for recording: Manifest, notaries: [NotaryEndpoint], all: Bool = false) async -> Evidence? {
        var m = recording
        let old = m.evidence
        m.evidence = nil
        let keys = signers(m)
        let hadAll = old.map { $0.every <= 1 && !$0.received.isEmpty } ?? false
        let most = Draw(m, keys).every
        // another one would draw others than are there already
        let every = all || hadAll ? 1 : old.map { $0.every > 1 && $0.every <= most ? $0.every : most } ?? most
        let had = ((old?.ticks ?? []) + m.blocks).filter { $0.block.isKind(.tick) && $0.problem() == nil }
        let all = every == 1
        var shown = await withTaskGroup(of: Shown?.self) { g in
            for e in notaries { g.addTask { await one(e, m, had, all) } }
            return await g.reduce(into: [Shown]()) { if let s = $1 { $0.append(s) } }
        }
        let twice = all ? [] : await drawn(m, keys, had, &shown, every)
        // a recording made just now is linked by the other notaries a moment later
        let until = Timeline.now + linkedAfter
        var found = had, first = true
        while true {
            let last = Timeline.now > until
            let gaps = unlinked(m, shown, found)
            if gaps.isEmpty { break }
            // one that stopped receiving before the others is linked somewhere in the middle of their logs
            if last || first { for (of, by) in gaps { found += await around(shown[of], shown[by], last) } }
            first = false
            if last { break }
            let more = await withTaskGroup(of: (Int, [UInt64: Signed]).self) { g in
                for (i, s) in shown.enumerated() where s.last < .max - 1000 {
                    g.addTask { (i, await Online.log(s.endpoint, from: s.last + 1, to: s.last + 1000, tries: 1, timeout: 2).ticks) }
                }
                return await g.reduce(into: [(Int, [UInt64: Signed])]()) { $0.append($1) }
            }
            for (i, new) in more {
                let key = shown[i].log.notary
                let sound = new.filter { $0.value.block.author == key && $0.value.problem() == nil }
                shown[i].log.ticks.merge(sound) { a, _ in a }
            }
            try? await Task.sleep(for: .seconds(again))
        }
        if all || !unlinked(m, shown, found).isEmpty { found += await strangers(m, shown, found) }
        var signatures = [String: String]()
        let wanted = Dictionary(m.blocks.filter { $0.block.beaconData != nil }.map { ($0.id.hex, $0.block) }, uniquingKeysWith: { a, _ in a })
        for e in notaries {
            guard case .value(let v) = await HTTP.ask(e.path("/v2/signatures"), tries: 1, timeout: 2), let held = v as? [String: String] else { continue }
            for (id, s) in held { if let b = wanted[id], Evidence.signs(s, b) { signatures[id] = s } }
        }
        var made = Evidence.gather(m, trusted: keys, shown.map(\.log), others: found, beacons: signatures, every: every)
        made.ticks += twice
        guard let old else {
            let now = Evidence.merged(m, made, Evidence(every: every, received: [], ticks: [], beacons: [:]))
            return now.received.isEmpty ? nil : now
        }
        let now = Evidence.merged(m, made, old)
        var same = now
        same.every = old.every
        func said(_ e: Evidence) -> (right: Bool, complete: Bool) {
            m.evidence = e
            let (checks, said) = Evidence.check(m, trusted: keys)
            return (checks.allSatisfy(\.ok), said.complete)
        }
        // Nobody may have answered well enough for what was asked for: then what was whole before stays. But not if
        // something speaks against a notary now.
        guard said(now) == (true, false) else { return now }
        return [same, old].first { said($0) == (true, true) } ?? now
    }

    // Which notary's run no tick of which other links, as far as is known.
    private static func unlinked(_ m: Manifest, _ shown: [Shown], _ found: [Signed]) -> [(of: Int, by: Int)] {
        let linked = shown.map { s -> Set<Hash32> in
            let mine = (m.blocks + found + Array(s.log.ticks.values)).filter { $0.block.isKind(.tick) && $0.block.author == s.log.notary }
            return Set(mine.flatMap { $0.block.links(Rel.tick) })
        }
        return shown.indices.flatMap { of in
            let run = Evidence.unbroken(shown[of].log.ticks, from: shown[of].needed.upperBound).map { $0.value.id }
            return shown.indices.filter { by in by != of && !run.contains { linked[by].contains($0) } }.map { (of: of, by: $0) }
        }
    }

    private static func ticks(_ e: NotaryEndpoint, _ from: UInt64, _ limit: Int) async -> [Signed] {
        guard case .value(let v) = await HTTP.ask(e.path("/v2/ticks?from=\(from)&limit=\(limit)"), tries: 1, timeout: 2) else { return [] }
        return (v as? [Any] ?? []).compactMap { try? Wire.signed($0) }
    }

    // The ticks one notary made just after the last one needed of the other, unless they are not out yet.
    private static func around(_ of: Shown, _ by: Shown, _ now: Bool) async -> [Signed] {
        let fromMs = of.endMs
        guard case .value(let v) = await HTTP.ask(by.endpoint.path("/v2/head"), tries: 1, timeout: 2), let head = try? Wire.signed(v),
              now || head.block.timeMs >= plus(fromMs, UInt64(linkedAfter * 1000)) else { return [] }
        var (lo, hi) = (UInt64(0), head.block.seq)
        while hi > lo, hi - lo > 250 {
            let mid = lo + (hi - lo) / 2
            guard let t = await ticks(by.endpoint, mid, 1).first else { return [] }
            if t.block.timeMs < fromMs { lo = mid } else { hi = mid }
        }
        let run = Set(of.log.ticks.values.filter { $0.block.seq >= of.needed.upperBound }.map(\.id))
        var out = [Signed]()
        for _ in 0..<3 {
            let page = await ticks(by.endpoint, lo, 1000)
            guard let last = page.last?.block else { break }
            out += page.filter { t in
                guard t.block.isKind(.tick), t.block.author == by.log.notary, !t.block.links(Rel.tick).isEmpty else { return false }
                return t.problem() == nil
            }
            let reached = out.contains { t in t.block.links(Rel.tick).contains { run.contains($0) } }
            if reached || last.seq < lo || last.seq == .max || last.timeMs > plus(fromMs, 5000) { break }
            lo = last.seq + 1
        }
        return out
    }

    // Ticks that some notary linked and that are in no log here.
    private static func strangers(_ m: Manifest, _ shown: [Shown], _ found: [Signed]) async -> [Signed] {
        let held = (m.blocks + found + shown.flatMap { Array($0.log.ticks.values) }).filter { $0.block.isKind(.tick) }
        var known = Set(held.map(\.id)), strange = [(NotaryEndpoint, Hash32)]()
        for t in held {
            guard let s = shown.first(where: { $0.log.notary == t.block.author }) else { continue }
            strange += t.block.links(Rel.tick).filter { known.insert($0).inserted }.map { (s.endpoint, $0) }
        }
        strange = Array(strange.prefix(others))
        var out = [Signed]()
        for start in stride(from: 0, to: strange.count, by: 16) {
            out += await withTaskGroup(of: Signed?.self) { g in
                for (e, id) in strange.dropFirst(start).prefix(16) {
                    g.addTask {
                        guard case .value(let v) = await HTTP.ask(e.path("/v2/block/\(id.hex)"), tries: 1, timeout: 2), let t = try? Wire.signed(v) else { return nil }
                        return t.id == id && t.block.isKind(.tick) && t.problem() == nil ? t : nil
                    }
                }
                return await g.reduce(into: [Signed]()) { if let t = $1 { $0.append(t) } }
            }
        }
        return out
    }

    private static func one(_ e: NotaryEndpoint, _ m: Manifest, _ had: [Signed], _ all: Bool) async -> Shown? {
        guard let key = try? await e.withKey().key, let n = Evidence.span(m, key) else { return nil }
        let lo = all ? n.lowerBound : n.upperBound, hi = n.upperBound
        let held = Dictionary(had.filter { $0.block.author == key && $0.block.seq >= lo }.map { ($0.block.seq, $0) }, uniquingKeysWith: { a, _ in a })
        let until = Timeline.now + coveredAfter
        var ticks = [UInt64: Signed]()
        // the last receipt is covered by the tick after it, which may not be out yet
        while true {
            let answer = await Online.log(e, from: lo, to: hi, tries: 1, timeout: 3)
            ticks = answer.ticks.filter { $0.key >= lo && $0.key <= hi }
            if ticks[hi] != nil || held[hi] != nil || answer.silentFrom != .max || Timeline.now > until { break }
            try? await Task.sleep(for: .seconds(again))
        }
        // what it does not give now it may have given before
        if ticks[hi] == nil {
            guard let after = Evidence.unbroken(held, from: hi).last?.seq else { return nil }
            ticks.merge(held.filter { $0.key <= after }) { a, _ in a }
        }
        let leaves = all ? await Online.leaves(e, from: n.lowerBound, to: n.upperBound, tries: 1, timeout: 3).leaves : [:]
        return Shown(endpoint: e, log: NotaryLog(notary: key, ticks: ticks, leaves: leaves), needed: n)
    }
}
