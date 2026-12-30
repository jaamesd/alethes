import Foundation

// Checks that need the witnesses' logs. Port of alethes-cli online.rs with the same check names.
public enum OnlineVerifier {
    private struct RawInclusion: Decodable {
        let index: UInt64?
        let count: UInt64?
        let proof: [Hash32]?
    }

    private struct RawEntry: Decodable {
        let id: String?
        let receipt: Signed<Receipt>?
        let inclusion: RawInclusion?
    }

    private struct RawSession: Decodable {
        let entries: [RawEntry]?
    }

    private static func check(_ name: String, _ seen: Int, _ fails: [String]) -> Check {
        Check(name: name, ok: fails.isEmpty, detail: fails.isEmpty ? "\(seen) checked" : fails.prefix(3).joined(separator: "; "))
    }

    private static func logRange(_ c: WitnessClient, from: UInt64, to: UInt64) async -> [UInt64: Signed<Tick>] {
        var out = [UInt64: Signed<Tick>]()
        var next = from
        while next <= to {
            guard let data = try? await c.get("/v1/ticks?from=\(next)&limit=1000"),
                  let batch = try? AlethesJSON.decode([Signed<Tick>].self, from: data), let last = batch.last
            else { break }
            next = last.body.seq + 1
            for t in batch {
                out[t.body.seq] = t
            }
        }
        return out
    }

    public static func checks(_ m: Manifest, witnesses: [WitnessClient], drand: Bool = true) async -> [Check] {
        let sid = m.open.id
        var tickFails = [String](), inclFails = [String](), sessFails = [String]()
        var tickSeen = 0, inclSeen = 0

        for c in witnesses {
            guard let pk = c.pinnedKey else { continue }
            let url = c.urlString
            let mine = m.ticks.filter { $0.body.witness == pk }
            let receipts = m.receipts.filter { $0.body.witness == pk }
            let seqs = mine.map(\.body.seq) + receipts.map { $0.body.tickSeq + 1 }
            guard let lo = seqs.min(), let hi = seqs.max() else { continue }
            let log = await logRange(c, from: lo, to: hi)

            var prev: Signed<Tick>?
            for seq in lo...hi {
                guard let t = log[seq] else {
                    prev = nil
                    continue
                }
                if !t.verify(pk) || (prev != nil && t.body.prev != prev!.id) {
                    tickFails.append("\(url): published log is not a valid chain at \(seq)")
                }
                prev = t
            }
            for t in mine {
                tickSeen += 1
                if log[t.body.seq]?.id != t.id {
                    tickFails.append("tick \(t.body.seq) is not in the log \(url) publishes")
                }
            }

            for r in receipts {
                inclSeen += 1
                guard let data = try? await c.get("/v1/entry/\(r.body.entry.hex)"), let v = try? AlethesJSON.decode(RawEntry.self, from: data) else {
                    inclFails.append("\(url) does not know entry \(r.body.entry.short)")
                    continue
                }
                if v.receipt?.id != r.id {
                    inclFails.append("\(url) logged a different receipt for \(r.body.entry.short)")
                    continue
                }
                guard let inc = v.inclusion, let index = inc.index, let count = inc.count, let proof = inc.proof, let tick = log[r.body.tickSeq + 1] else {
                    inclFails.append("no inclusion proof yet for \(r.body.entry.short)")
                    continue
                }
                if UInt64(tick.body.count) != count || !Merkle.verify(id: r.id, index: Int(index), count: Int(count), path: proof, root: tick.body.root) {
                    inclFails.append("inclusion proof for \(r.body.entry.short) does not verify")
                }
            }

            let view = (try? await c.get("/v1/session/\(sid.hex)")).flatMap { try? AlethesJSON.decode(RawSession.self, from: $0) }
            let logged = (view?.entries ?? []).compactMap(\.id)
            let ours = [sid.hex] + m.commits.map(\.id.hex) + (m.close.map { [$0.id.hex] } ?? [])
            if logged != ours {
                sessFails.append("\(url) holds a different history for this session")
            }
        }

        var out = [
            check("online.ticks", tickSeen, tickFails),
            check("online.inclusion", inclSeen, inclFails),
            check("online.session", witnesses.count, sessFails),
        ]

        var values = [String: [UInt8]]()
        var rounds = [(String, UInt64)]()
        for s in m.commits.flatMap(\.body.slots) {
            for a in s.beacons where a.kind == Proto.anchorDrand {
                let k = "\(a.source)/\(a.index)"
                if values[k] == nil {
                    rounds.append((a.source, a.index))
                }
                values[k] = a.value.bytes
            }
        }
        if drand && !rounds.isEmpty {
            rounds.sort { ($0.0, $0.1) < ($1.0, $1.1) }
            var fails = [String]()
            for (chain, round) in rounds.prefix(32) {
                let got = await Beacons.fetchDrand(chain: chain, round: round)
                if got?.value.bytes != values["\(chain)/\(round)"] {
                    fails.append("drand round \(round) does not match the published value")
                }
            }
            out.append(check("online.beacons", min(rounds.count, 32), fails))
        }
        return out
    }
}

// Brings a bundle on disk up to date with what the witnesses hold: late receipts, ticks that
// were missing, inclusion proofs, and entries the app posted but never got to write down.
public enum LogSync {
    public struct Result: Sendable {
        public var receiptsAdded = 0
        public var ticksAdded = 0
        public var entriesAdded = 0
        public var proofsAdded = 0
        public var errors: [String] = []
    }

    public static func refresh(dir: URL, witnesses: [WitnessClient]) async -> Result {
        var out = Result()
        guard var m = try? Manifest.load(dir: dir) else {
            out.errors.append("manifest.json is unreadable")
            return out
        }
        var side = Sidecar.load(dir: dir) ?? Sidecar()
        let sid = m.open.id
        let pk = m.open.body.sessionPk

        for c in witnesses {
            do {
                if c.pinnedKey == nil {
                    try await c.info()
                }
                let key = c.key
                if !side.witnesses.contains(where: { $0.key == key }) {
                    side.witnesses.append(.init(key: key, url: c.urlString))
                }
                let view = try await c.session(sid)
                for e in view.entries {
                    switch e.entry {
                    case .commit(let cm) where Int(cm.body.index) == m.commits.count:
                        if cm.verify(pk), cm.body.session == sid, cm.body.prev == (m.commits.last?.id ?? sid), m.close == nil {
                            m.commits.append(cm)
                            out.entriesAdded += 1
                        }
                    case .close(let cl) where m.close == nil:
                        if cl.verify(pk), cl.body.session == sid, Int(cl.body.count) == m.commits.count, cl.body.last == (m.commits.last?.id ?? sid) {
                            m.close = cl
                            out.entriesAdded += 1
                        }
                    default:
                        break
                    }
                    let known = Set(m.entries.map(\.id))
                    guard known.contains(e.id) else { continue }
                    if !m.receipts.contains(where: { $0.id == e.receipt.id }) {
                        m.receipts.append(e.receipt)
                        out.receiptsAdded += 1
                    }
                    if let p = e.inclusion, side.inclusion[e.receipt.id.hex] == nil {
                        side.inclusion[e.receipt.id.hex] = p
                        out.proofsAdded += 1
                    }
                }
                var wanted = [Hash32: UInt64]()
                for t in m.open.body.ticks where t.witness == key {
                    wanted[t.id] = t.seq
                }
                for t in m.commits.flatMap(\.body.slots).flatMap(\.ticks) where t.witness == key {
                    wanted[t.id] = t.seq
                }
                for r in m.receipts where r.body.witness == key {
                    wanted[r.body.tickId] = r.body.tickSeq
                }
                let have = Set(m.ticks.map(\.id))
                for (id, seq) in wanted where !have.contains(id) {
                    let t = try await c.tick(seq: seq)
                    if t.id == id {
                        m.ticks.append(t)
                        out.ticksAdded += 1
                    }
                }
            } catch {
                out.errors.append("\(c.urlString): \(error)")
            }
        }
        m.ticks.sort { ($0.body.witness, $0.body.seq) < ($1.body.witness, $1.body.seq) }
        do {
            try m.save(dir: dir)
            try side.save(dir: dir)
        } catch {
            out.errors.append("saving: \(error.localizedDescription)")
        }
        return out
    }
}
