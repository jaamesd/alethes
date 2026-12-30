import Foundation

public extension NotaryEndpoint {
    // The same endpoint with the key it reports, for a verifier that trusts it by address.
    func withKey() async throws -> NotaryEndpoint { NotaryEndpoint(url: url, key: try await HTTP.key(self)) }
}

// Checks that need the notaries' logs: the bundle's ticks are on the published chain and its receipts
// are under them. A notary publishes only leaves, so it is never told what is looked for. Beacon
// values are re-fetched only by the Rust verifier, so a report from here never claims to have
// confirmed them.
public enum Online {
    // more ticks than this are no one recording's
    private static let longest: UInt64 = 20_000_000

    private static func check(_ name: String, _ seen: Int, _ fails: [String]) -> Check {
        Check(name: name, ok: fails.isEmpty, detail: fails.isEmpty ? "\(seen) checked" : fails.prefix(3).joined(separator: "; "))
    }

    // `silentFrom` is where the notary stopped answering, past the end if it never did.
    static func log(_ e: NotaryEndpoint, from: UInt64, to: UInt64, tries: Int = 3, timeout: Double = 30) async -> (ticks: [UInt64: Signed], silentFrom: UInt64) {
        var out = [UInt64: Signed]()
        var next = from
        while next <= to {
            let answer = await HTTP.ask(e.path("/v2/ticks?from=\(next)&limit=1000"), tries: tries, timeout: timeout)
            if case .silent = answer { return (out, next) }
            guard case .value(let v) = answer, let list = v as? [Any] else { break }
            let batch = list.compactMap { try? Wire.signed($0) }
            guard let last = batch.last, last.block.seq >= next else { break }
            for t in batch { out[t.block.seq] = t }
            if last.block.seq >= to { break }
            next = last.block.seq + 1
        }
        return (out, .max)
    }

    // One tick and the leaves under it.
    static func tick(_ e: NotaryEndpoint, _ seq: UInt64) async -> (tick: Signed, leaves: [Hash32])? {
        async let ticks = HTTP.ask(e.path("/v2/ticks?from=\(seq)&limit=1"), tries: 2, timeout: 3)
        async let leaves = HTTP.ask(e.path("/v2/leaves?from=\(seq)&limit=1"), tries: 2, timeout: 3)
        guard case .value(let v) = await ticks, let t = (v as? [Any])?.lazy.compactMap({ try? Wire.signed($0) }).first, t.block.seq == seq,
              case .value(let page) = await leaves, let given = (page as? [String: Any])?["ticks"] as? [[String: Any]] else { return nil }
        let under = given.first { Wire.unsigned($0["seq"]) == seq }?["leaves"] as? [String] ?? []
        return (t, under.compactMap { Hash32(hex: $0) })
    }

    // The leaves published for each tick that has any; `refused` if the notary has none to give.
    static func leaves(_ e: NotaryEndpoint, from: UInt64, to: UInt64, tries: Int = 3, timeout: Double = 30) async -> (leaves: [UInt64: [Hash32]], silentFrom: UInt64, refused: Bool) {
        var out = [UInt64: [Hash32]]()
        var next = from
        while next <= to {
            let answer = await HTTP.ask(e.path("/v2/leaves?from=\(next)&limit=1000"), tries: tries, timeout: timeout)
            if case .silent = answer { return (out, next, false) }
            guard case .value(let v) = answer, let page = v as? [String: Any], let after = Wire.unsigned(page["next"]),
                  let ticks = page["ticks"] as? [[String: Any]] else { return (out, .max, true) }
            for t in ticks {
                if let seq = Wire.unsigned(t["seq"]) { out[seq] = (t["leaves"] as? [String] ?? []).compactMap { Hash32(hex: $0) } }
            }
            guard after > next else { break }
            next = after
        }
        return (out, .max, false)
    }

    public static func unreached(_ urls: [String]) -> Check {
        Check(name: "online.reached", ok: false, detail: urls.map { "\($0) did not answer" }.joined(separator: "; "))
    }

    // `unreached` names notaries already found not to answer.
    public static func checks(_ m: Manifest, notaries: [NotaryEndpoint], unreached: [String] = []) async -> [Check] {
        var tickFails = [String](), inclusionFails = [String]()
        var ticksSeen = 0, receiptsSeen = 0
        var silent = unreached
        for e in notaries {
            let mine = m.blocks.filter { $0.block.author == e.key }
            let ticks = mine.filter { $0.block.isKind(.tick) }, receipts = mine.filter { $0.block.isKind(.receipt) }
            let seqs = ticks.map(\.block.seq) + receipts.map { Evidence.covering($0.block) }
            guard let lo = seqs.min(), let hi = seqs.max() else { continue }
            if hi - lo > longest || hi == .max {
                tickFails.append("ticks \(lo) to \(hi) are no one recording's")
                continue
            }
            // a receipt is included by the tick after it, which may not be out yet
            for _ in 0..<30 {
                guard let head = try? Wire.signed(try await HTTP.json(e.path("/v2/head"))), head.block.seq < hi else { break }
                try? await Task.sleep(for: .milliseconds(100))
            }
            let (log, silentFrom) = await log(e, from: lo, to: hi)
            var prev: Signed?
            for seq in lo...hi {
                guard let t = log[seq] else {
                    prev = nil
                    if seq < silentFrom { tickFails.append("\(e.url) publishes no tick \(seq)") }
                    continue
                }
                let valid = t.block.isKind(.tick) && t.block.author == e.key && t.problem() == nil
                if !valid || (prev != nil && t.block.link(Rel.prev) != prev!.id) {
                    tickFails.append("\(e.url): published log is not a valid chain at \(seq)")
                }
                prev = t
            }
            for t in ticks where t.block.seq < silentFrom {
                ticksSeen += 1
                if log[t.block.seq]?.id != t.id { tickFails.append("tick \(t.block.seq) is not in the log \(e.url) publishes") }
            }
            let covering = receipts.map { Evidence.covering($0.block) }
            let given = await leaves(e, from: covering.min() ?? 1, to: covering.max() ?? 0)
            if min(silentFrom, given.silentFrom) != .max { silent.append("\(e.url)") }
            if given.refused {
                inclusionFails.append("\(e.url) does not publish its leaves")
                continue
            }
            // what a tick covers is only known once the leaves given for it make its root
            var rooted = [UInt64: Set<Hash32>?]()
            for r in receipts {
                let seq = r.block.seq + 1
                if seq >= silentFrom || seq >= given.silentFrom { continue }
                receiptsSeen += 1
                if rooted[seq] == nil {
                    let own = given.leaves[seq] ?? []
                    let tick = log[seq]?.block.tickData
                    rooted[seq] = .some(tick.map { Int($0.count) == own.count && Merkle.root(own) == $0.root } == true ? Set(own) : nil)
                }
                if let covered = rooted[seq] ?? nil {
                    if !covered.contains(r.id) { inclusionFails.append("receipt \(r.id.short) is not under tick \(seq) of \(e.url)") }
                } else {
                    inclusionFails.append("the leaves \(e.url) gives for tick \(seq) do not make its root")
                }
            }
        }
        let all = [
            check("online.ticks", ticksSeen, tickFails), check("online.inclusion", receiptsSeen, inclusionFails),
        ]
        return silent.isEmpty ? all : all + [Online.unreached(silent)]
    }
}
