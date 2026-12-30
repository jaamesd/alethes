import AlethesKit
import CoreGraphics
import Foundation

// The session as a DAG: time runs left to right, one lane per kind of object.
public struct GraphModel: Sendable {
    public enum NodeKind: String, Sendable, CaseIterable {
        case beacon, tick, slot, open, commit, close, receipt
    }

    public enum EdgeKind: String, Sendable, CaseIterable, Identifiable {
        case challenge
        case chaining
        case contains
        case receipt
        case inclusion
        case prev
        case anchor

        public var id: String { rawValue }

        public var label: String {
            switch self {
            case .challenge: return "tick → slot"
            case .chaining: return "receipt → slot"
            case .contains: return "slot → commit"
            case .receipt: return "commit → receipt"
            case .inclusion: return "receipt → log"
            case .prev: return "prev chain"
            case .anchor: return "anchors"
            }
        }
    }

    public struct Node: Identifiable, Sendable {
        public var id: String
        public var kind: NodeKind
        public var lane: Int
        public var timeMs: UInt64
        public var title: String
        public var rgb: [UInt8]?
        // nil when there is nothing to verify (beacons, slots)
        public var signatureOK: Bool?
        // receipts only: proven to be in the witness's log
        public var included: Bool?
        public var details: [(String, String)]
    }

    public struct Edge: Sendable {
        public var from: Int
        public var to: Int
        public var kind: EdgeKind
    }

    public struct Lane: Sendable {
        public var title: String
        public var kind: NodeKind
    }

    public private(set) var lanes: [Lane] = []
    public private(set) var nodes: [Node] = []
    public private(set) var edges: [Edge] = []
    public private(set) var t0: UInt64 = 0
    public private(set) var t1: UInt64 = 0
    // anchors naming a peer tick that is not in the bundle, so no edge can be drawn
    public private(set) var unresolvedPeerHeads = 0
    private var index: [String: Int] = [:]

    public var durationMs: UInt64 { t1 > t0 ? t1 - t0 : 1 }

    private mutating func lane(_ title: String, _ kind: NodeKind) -> Int {
        if let i = lanes.firstIndex(where: { $0.title == title }) { return i }
        lanes.append(Lane(title: title, kind: kind))
        return lanes.count - 1
    }

    @discardableResult
    private mutating func add(_ n: Node) -> Int {
        if let i = index[n.id] { return i }
        nodes.append(n)
        index[n.id] = nodes.count - 1
        return nodes.count - 1
    }

    private mutating func link(_ from: String, _ to: String, _ kind: EdgeKind) {
        guard let a = index[from], let b = index[to], a != b else { return }
        edges.append(Edge(from: a, to: b, kind: kind))
    }

    static func anchorId(_ a: Anchor) -> String { "anchor:\(a.kind):\(a.source):\(a.index)" }

    public init(manifest m: Manifest, sidecar: Sidecar?, report: Report, trusted: Set<Hash32>) {
        let sid = m.open.id
        let pk = m.open.body.sessionPk
        var ticks = m.ticks
        let known = Set(ticks.map(\.id))
        var extra = Set<Hash32>()
        for p in (sidecar?.inclusion ?? [:]).values where !known.contains(p.tick.id) && extra.insert(p.tick.id).inserted {
            ticks.append(p.tick)
        }
        ticks.sort { ($0.body.witness, $0.body.seq) < ($1.body.witness, $1.body.seq) }
        var witnesses = [Hash32]()
        for w in (sidecar?.witnesses.map(\.key) ?? []) + m.open.body.ticks.map(\.witness) + ticks.map(\.body.witness) + m.receipts.map(\.body.witness) where !witnesses.contains(w) {
            witnesses.append(w)
        }

        // lanes top to bottom: outside randomness, witness logs, then the prover's own chain
        let anchorKinds = Set(ticks.flatMap(\.body.anchors).map(\.kind)).union(m.commits.flatMap(\.body.slots).flatMap(\.beacons).map(\.kind))
        var beaconLane = [UInt8: Int]()
        for k in [Proto.anchorDrand, Proto.anchorNist, Proto.anchorBitcoin] where anchorKinds.contains(k) {
            beaconLane[k] = lane(anchorKindName(k), .beacon)
        }
        var tickLane = [Hash32: Int]()
        for w in witnesses {
            tickLane[w] = lane("ticks \(w.short)", .tick)
        }
        let slotLane = lane("slots", .slot)
        let commitLane = lane("commits", .commit)
        var receiptLane = [Hash32: Int]()
        for w in witnesses {
            receiptLane[w] = lane("receipts \(w.short)", .receipt)
        }

        func anchorNode(_ a: Anchor, at t: UInt64) -> Node? {
            guard let l = beaconLane[a.kind] else { return nil }
            return Node(id: Self.anchorId(a), kind: .beacon, lane: l, timeMs: t, title: "\(a.index)", rgb: nil, signatureOK: nil, details: [
                ("kind", anchorKindName(a.kind)), ("source", a.source), (anchorIndexName(a.kind), "\(a.index)"), ("value", a.value.hex),
                ("first seen at", t.clockTime),
            ])
        }

        for t in ticks {
            let b = t.body
            guard let l = tickLane[b.witness] else { continue }
            let id = "tick:\(t.id.hex)"
            add(Node(id: id, kind: .tick, lane: l, timeMs: b.timeMs, title: "\(b.seq)", rgb: nil, signatureOK: trusted.contains(b.witness) && t.verify(b.witness), details: [
                ("tick id", t.id.hex), ("witness", b.witness.hex), ("seq", "\(b.seq)"), ("time", b.timeMs.clockTime), ("entropy", b.entropy.hex),
                ("prev", b.prev.hex), ("receipts in this tick", "\(b.count)"), ("merkle root", b.root.hex), ("anchors", "\(b.anchors.count)"),
                ("trusted", trusted.contains(b.witness) ? "yes" : "no"), ("in manifest", extra.contains(t.id) ? "no, from the inclusion proof" : "yes"),
            ]))
        }
        for t in ticks {
            let id = "tick:\(t.id.hex)"
            link("tick:\(t.body.prev.hex)", id, .prev)
            for a in t.body.anchors {
                if a.kind == Proto.anchorTick {
                    let peer = Hash32(a.value.bytes).map { "tick:\($0.hex)" } ?? ""
                    if index[peer] != nil {
                        link(peer, id, .anchor)
                    } else {
                        unresolvedPeerHeads += 1
                    }
                } else if let n = anchorNode(a, at: t.body.timeMs) {
                    add(n)
                    link(n.id, id, .anchor)
                }
            }
        }

        func entryNode(_ id: Hash32, _ kind: NodeKind, _ title: String, _ t: UInt64, _ ok: Bool, _ details: [(String, String)]) {
            add(Node(id: "entry:\(id.hex)", kind: kind, lane: commitLane, timeMs: t, title: title, rgb: nil, signatureOK: ok, details: details))
        }
        let o = m.open.body
        entryNode(sid, .open, "open", o.clientTimeMs, m.open.verify(pk), [
            ("session id", sid.hex), ("session key", pk.hex), ("declared mode", "\(o.mode) (\(modeName(o.mode).lowercased()))"), ("emitters", String(o.emitters, radix: 2)),
            ("slot / segment", "\(o.slotMs) / \(o.segmentMs) ms"), ("client time", o.clientTimeMs.clockTime), ("device", o.device),
        ])
        for tr in o.ticks {
            link("tick:\(tr.id.hex)", "entry:\(sid.hex)", .challenge)
        }

        let slotReports = Dictionary(report.slots.map { ($0.index, $0) }, uniquingKeysWith: { a, _ in a })
        let segReports = Dictionary(report.segments.map { ($0.index, $0) }, uniquingKeysWith: { a, _ in a })
        var prev = sid
        for c in m.commits {
            let b = c.body
            let cid = c.id
            let sr = segReports[b.index]
            entryNode(cid, .commit, "\(b.index)", b.tEndMs, c.verify(pk), [
                ("commit id", cid.hex), ("index", "\(b.index)"), ("prev", b.prev.hex), ("captured", "\(b.tStartMs.clockTime) – \(b.tEndMs.clockTime)"),
                ("parts", b.parts.map { "kind \($0.kind): \($0.len) B" }.joined(separator: ", ")), ("slots", "\(b.slots.count)"),
                ("forgery window", sr?.windowMsMax.map { "\(sr?.windowMsMin ?? $0)–\($0) ms" } ?? "unknown"),
            ])
            link("entry:\(prev.hex)", "entry:\(cid.hex)", .prev)
            prev = cid
            for s in b.slots {
                let rep = slotReports[s.index]
                let pat = Pattern(session: sid, slot: s)
                let id = "slot:\(s.index)"
                add(Node(id: id, kind: .slot, lane: slotLane, timeMs: s.tMs, title: "\(s.index)", rgb: pat.rgb, signatureOK: nil, details: [
                    ("slot", "\(s.index) in commit \(b.index)"), ("shown at", s.tMs.clockTime), ("colour", pat.colorName), ("torch level", "\(pat.torchLevel)"),
                    ("QR", pat.qr), ("QR, lower", pat.qr2), ("seed", pat.seed.hex), ("ticks", s.ticks.map { "\($0.witness.short)#\($0.seq)" }.joined(separator: ", ")),
                    ("receipts folded in", "\(s.receipts.count)"), ("client beacons", "\(s.beacons.count)"),
                    ("forgery window", rep?.windowMs.map { "\($0) ms" } ?? "unknown"),
                ]))
                for tr in s.ticks {
                    link("tick:\(tr.id.hex)", id, .challenge)
                }
                for a in s.beacons {
                    if let n = anchorNode(a, at: s.tMs) {
                        add(n)
                        link(n.id, id, .anchor)
                    }
                }
                link(id, "entry:\(cid.hex)", .contains)
            }
        }
        let receiptTimes = Dictionary(grouping: m.receipts, by: \.body.entry).mapValues { $0.map(\.body.recvTimeMs).min() ?? 0 }
        if let cl = m.close {
            let last = m.commits.last?.body.tEndMs ?? o.clientTimeMs
            entryNode(cl.id, .close, "close", max(last, receiptTimes[cl.id] ?? last), cl.verify(pk), [
                ("close id", cl.id.hex), ("commits", "\(cl.body.count)"), ("last", cl.body.last.hex),
            ])
            link("entry:\(prev.hex)", "entry:\(cl.id.hex)", .prev)
        }

        let names = Dictionary(m.entries.map { ($0.id, $0.name) }, uniquingKeysWith: { a, _ in a })
        for r in m.receipts {
            let b = r.body
            guard let l = receiptLane[b.witness] else { continue }
            let id = "receipt:\(r.id.hex)"
            let proof = sidecar?.inclusion[r.id.hex]
            let proven = proof?.verifies(for: r) ?? false
            add(Node(id: id, kind: .receipt, lane: l, timeMs: b.recvTimeMs, title: names[b.entry].map { $0.replacingOccurrences(of: "commit ", with: "") } ?? "?", rgb: nil, signatureOK: trusted.contains(b.witness) && r.verify(b.witness), included: proven, details: [
                ("receipt id", r.id.hex), ("for", names[b.entry] ?? "an entry that is not in the manifest"), ("entry id", b.entry.hex), ("witness", b.witness.hex),
                ("received", b.recvTimeMs.clockTime), ("newest tick then", "#\(b.tickSeq)"),
                ("log inclusion", proven ? "proven in tick #\(b.tickSeq + 1), leaf \(proof!.index) of \(proof!.count)" : "not proven yet"),
            ]))
            link("entry:\(b.entry.hex)", id, .receipt)
            if proven, let p = proof {
                link(id, "tick:\(p.tick.id.hex)", .inclusion)
            }
        }
        // a slot's receipts are known only by id, so these edges need the receipt nodes first
        for s in m.commits.flatMap(\.body.slots) {
            for rid in s.receipts {
                link("receipt:\(rid.hex)", "slot:\(s.index)", .chaining)
            }
        }

        t0 = nodes.map(\.timeMs).min() ?? 0
        t1 = nodes.map(\.timeMs).max() ?? 0
    }

    public func count(_ kind: NodeKind) -> Int { nodes.filter { $0.kind == kind }.count }
    public func count(_ kind: EdgeKind) -> Int { edges.filter { $0.kind == kind }.count }

    public struct Layout: Sendable {
        public var size: CGSize
        public var points: [CGPoint]
        public var laneY: [CGFloat]
    }

    public static let laneHeight: CGFloat = 46
    public static let margin: CGFloat = 26

    public func layout(pxPerSecond: CGFloat) -> Layout {
        let laneY = lanes.indices.map { Self.margin + CGFloat($0) * Self.laneHeight + Self.laneHeight / 2 }
        var lastX = [Int: CGFloat]()
        var stagger = [Int: Int]()
        var points = [CGPoint](repeating: .zero, count: nodes.count)
        // nodes that would overlap in a lane are nudged alternately up and down
        for i in nodes.indices.sorted(by: { nodes[$0].timeMs < nodes[$1].timeMs }) {
            let n = nodes[i]
            let x = Self.margin + CGFloat(n.timeMs - t0) / 1000 * pxPerSecond
            var y = laneY[n.lane]
            if let lx = lastX[n.lane], x - lx < 14 {
                stagger[n.lane, default: 0] += 1
                y += stagger[n.lane]! % 2 == 1 ? 11 : -11
            } else {
                stagger[n.lane] = 0
            }
            lastX[n.lane] = x
            points[i] = CGPoint(x: x, y: y)
        }
        let width = Self.margin * 2 + CGFloat(durationMs) / 1000 * pxPerSecond
        return Layout(size: CGSize(width: width, height: Self.margin * 2 + CGFloat(lanes.count) * Self.laneHeight), points: points, laneY: laneY)
    }

    public func nearest(to p: CGPoint, in layout: Layout, within radius: CGFloat = 22) -> Int? {
        var best: (Int, CGFloat)?
        for (i, q) in layout.points.enumerated() {
            let d = hypot(q.x - p.x, q.y - p.y)
            if d <= radius, d < (best?.1 ?? .infinity) {
                best = (i, d)
            }
        }
        return best?.0
    }

    public func edges(touching node: Int) -> [Edge] {
        edges.filter { $0.from == node || $0.to == node }
    }
}
